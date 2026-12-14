"""Mocked-store tests for the vLLM adapter; they do not exercise live Mooncake or RNGD DMA."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest
from vllm.v1.kv_offload.base import LookupResult, OffloadKey

from furiosa_opt_vllm.offload.mooncake import (
    FuriosaMooncakeTierManager,
    _namespace,
    _storage_key,
)


class _Buffer:
    def __init__(self, payload: bytes) -> None:
        self.payload = bytearray(payload)
        self.active = 0

    @contextmanager
    def access(self):
        self.active += 1
        try:
            yield memoryview(self.payload)
        finally:
            self.active -= 1


class _HostBufferPool:
    def __init__(self, pages: list[bytes]) -> None:
        self.buffers = [_Buffer(page) for page in pages]
        self.buffer_bytes = len(pages[0])

    def __len__(self) -> int:
        return len(self.buffers)

    def buffer(self, index: int) -> _Buffer:
        return self.buffers[index]

    def regions(self) -> list[tuple[int, int]]:
        return [(0x1000, len(self.buffers) * self.buffer_bytes)]


class _Store:
    def __init__(self) -> None:
        self.values: dict[str, bytes] = {}
        self.put_calls: list[tuple[list[str], list[list[int]], list[list[int]]]] = []
        self.get_calls: list[tuple[list[str], list[list[int]], list[list[int]]]] = []
        self.host: _HostBufferPool | None = None
        self.cleanup_calls: list[object] = []

    def unregister_buffer(self, address: int) -> int:
        self.cleanup_calls.append(("unregister", address))
        return 0

    def close(self) -> None:
        self.cleanup_calls.append("close")

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        return [int(key in self.values) for key in keys]

    def batch_put_from_multi_buffers(self, keys, addresses, sizes, _replicate_config):
        if self.host is not None:
            assert sum(buffer.active for buffer in self.host.buffers) == sum(map(len, addresses))
        self.put_calls.append((keys, addresses, sizes))
        for key, key_addresses, key_sizes in zip(keys, addresses, sizes, strict=True):
            self.values[key] = b"".join(
                ctypes.string_at(address, size)
                for address, size in zip(key_addresses, key_sizes, strict=True)
            )
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys, addresses, sizes):
        if self.host is not None:
            assert sum(buffer.active for buffer in self.host.buffers) == sum(map(len, addresses))
        self.get_calls.append((keys, addresses, sizes))
        results = []
        for key, key_addresses, key_sizes in zip(keys, addresses, sizes, strict=True):
            payload = self.values[key]
            cursor = 0
            for address, size in zip(key_addresses, key_sizes, strict=True):
                ctypes.memmove(address, payload[cursor : cursor + size], size)
                cursor += size
            results.append(cursor)
        return results


def _manager() -> tuple[FuriosaMooncakeTierManager, _HostBufferPool, _Store]:
    manager = FuriosaMooncakeTierManager.__new__(FuriosaMooncakeTierManager)
    host = _HostBufferPool([b"a" * 8, b"b" * 8, b"c" * 8, b"d" * 8])
    store = _Store()
    manager.namespace = "test-namespace"
    manager._blocks_per_chunk = 2
    manager._num_chunks = 2
    manager._block_size = 32  # vLLM's aligned chunk includes padding.
    manager.host = host
    manager.store = store
    store.host = host
    manager.replicate_config = object()
    manager._load_success = {}
    return manager, host, store


def test_vllm_tier_uses_registered_engine_pages_without_payload_copy() -> None:
    manager, host, store = _manager()
    keys = [OffloadKey(b"hash-0\x00\x00\x00\x00")]

    manager._store_batch(keys, [0])

    storage_key, addresses, sizes = store.put_calls[0]
    assert storage_key == [_storage_key(keys[0], manager.namespace)]
    assert sizes == [[8, 8]]
    assert addresses[0] == [
        ctypes.addressof(ctypes.c_ubyte.from_buffer(host.buffer(0).payload)),
        ctypes.addressof(ctypes.c_ubyte.from_buffer(host.buffer(1).payload)),
    ]
    assert store.values[storage_key[0]] == b"a" * 8 + b"b" * 8
    assert all(buffer.active == 0 for buffer in host.buffers)


def test_vllm_tier_loads_directly_into_engine_pages() -> None:
    manager, host, store = _manager()
    key = OffloadKey(b"hash-1\x00\x00\x00\x00")
    storage_key = _storage_key(key, manager.namespace)
    store.values[storage_key] = b"x" * 8 + b"y" * 8
    manager._load_success[11] = [False]

    manager._load_batch([key], [1], job_id=11)

    assert host.buffer(2).payload == b"x" * 8
    assert host.buffer(3).payload == b"y" * 8
    assert manager._load_success[11] == [True]
    assert store.get_calls[0][2] == [[8, 8]]
    assert all(buffer.active == 0 for buffer in host.buffers)


def test_submit_store_enqueues_the_io_callable() -> None:
    manager, _, store = _manager()
    key = OffloadKey(b"queued-store\x00\x00\x00\x00")
    tasks: list[Callable[[], None]] = []

    class _Pool:
        def enqueue_store(
            self, _job_id: int, _n_tasks: int, queued: list[Callable[[], None]]
        ) -> None:
            tasks.extend(queued)

    manager.events = None
    manager._job_bytes = {}
    manager._pool = _Pool()
    job = SimpleNamespace(job_id=21, keys=[key], chunk_ids=[0])

    manager.submit_store(job)

    assert store.put_calls == []
    assert len(tasks) == 1
    tasks[0]()
    assert store.values[_storage_key(key, manager.namespace)] == b"a" * 8 + b"b" * 8


def test_submit_load_enqueues_the_io_callable() -> None:
    manager, host, store = _manager()
    key = OffloadKey(b"queued-load\x00\x00\x00\x00")
    store.values[_storage_key(key, manager.namespace)] = b"x" * 8 + b"y" * 8
    tasks: list[Callable[[], None]] = []

    class _Pool:
        def enqueue_load(
            self, _job_id: int, _n_tasks: int, queued: list[Callable[[], None]]
        ) -> None:
            tasks.extend(queued)

    manager._job_bytes = {}
    manager._load_keys = {}
    manager._pool = _Pool()
    job = SimpleNamespace(job_id=22, keys=[key], chunk_ids=[1])

    manager.submit_load(job)

    assert host.buffer(2).payload == b"c" * 8
    assert manager._load_success[22] == [False]
    assert len(tasks) == 1
    tasks[0]()
    assert host.buffer(2).payload == b"x" * 8
    assert host.buffer(3).payload == b"y" * 8
    assert manager._load_success[22] == [True]


def test_failed_vllm_tier_load_releases_page_guards() -> None:
    manager, host, store = _manager()
    manager._load_success[11] = [False]
    store.batch_get_into_multi_buffers = lambda *_args: [0]  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="Mooncake GET failed"):
        manager._load_batch([OffloadKey(b"hash-2\x00\x00\x00\x00")], [0], job_id=11)

    assert manager._load_success[11] == [False]
    assert all(buffer.active == 0 for buffer in host.buffers)


def test_submit_store_enqueues_deferred_callback() -> None:
    manager, _, store = _manager()
    key = OffloadKey(b"hash-store\x00\x00\x00\x00")

    class _Pool:
        tasks: list[Callable[[], None]]

        def enqueue_store(
            self, job_id: int, task_count: int, tasks: list[Callable[[], None]]
        ) -> None:
            assert job_id == 12
            assert task_count == 1
            self.tasks = tasks

    pool = _Pool()
    manager._pool = pool
    manager.events = None
    manager._job_bytes = {}

    manager.submit_store(SimpleNamespace(job_id=12, keys=[key], chunk_ids=[0]))

    assert store.put_calls == []
    assert len(pool.tasks) == 1
    assert callable(pool.tasks[0])
    pool.tasks[0]()
    assert len(store.put_calls) == 1


def test_submit_load_enqueues_deferred_callback() -> None:
    manager, host, store = _manager()
    key = OffloadKey(b"hash-load\x00\x00\x00\x00")
    store.values[_storage_key(key, manager.namespace)] = b"x" * 8 + b"y" * 8

    class _Pool:
        tasks: list[Callable[[], None]]

        def enqueue_load(
            self, job_id: int, task_count: int, tasks: list[Callable[[], None]]
        ) -> None:
            assert job_id == 13
            assert task_count == 1
            self.tasks = tasks

    pool = _Pool()
    manager._pool = pool
    manager._load_keys = {}
    manager._load_success = {}
    manager._job_bytes = {}

    manager.submit_load(SimpleNamespace(job_id=13, keys=[key], chunk_ids=[1]))

    assert store.get_calls == []
    assert manager._load_success[13] == [False]
    assert len(pool.tasks) == 1
    assert callable(pool.tasks[0])
    pool.tasks[0]()
    assert host.buffer(2).payload == b"x" * 8
    assert host.buffer(3).payload == b"y" * 8
    assert manager._load_success[13] == [True]


@pytest.mark.parametrize(
    ("found", "expected"),
    [
        (None, LookupResult.RETRY),
        (False, LookupResult.MISS),
        (True, LookupResult.HIT),
    ],
)
def test_vllm_tier_maps_async_lookup_states(found, expected) -> None:
    manager = FuriosaMooncakeTierManager.__new__(FuriosaMooncakeTierManager)
    manager._lookup = SimpleNamespace(lookup=lambda *_args: found)

    assert manager.lookup(OffloadKey(b"hash-3\x00\x00\x00\x00"), object()) is expected


def test_shutdown_drains_before_unregistering_regions_and_is_idempotent() -> None:
    manager, _, store = _manager()
    events: list[object] = []
    manager._lookup = SimpleNamespace(shutdown=lambda: events.append("lookup"))

    class _Pool:
        def wait_idle(self) -> None:
            events.append("wait")

        def shutdown(self, *, wait: bool) -> None:
            events.append(("pool", wait))

    manager._pool = _Pool()
    manager.store = store
    manager._registered_regions = [0x10, 0x20]

    def unregister(address: int) -> int:
        events.append(("unregister", address))
        return 0

    store.unregister_buffer = unregister  # type: ignore[method-assign]
    store.close = lambda: events.append("close")  # type: ignore[method-assign]

    manager.shutdown()
    manager.shutdown()

    assert events == [
        "lookup",
        "wait",
        ("pool", True),
        ("unregister", 0x20),
        ("unregister", 0x10),
        "close",
    ]
    assert manager.store is None
    assert manager._registered_regions == []


def test_shutdown_finishes_cleanup_after_failures_and_reports_them() -> None:
    manager, _, store = _manager()
    events: list[object] = []
    manager._lookup = None

    class _Pool:
        def wait_idle(self) -> None:
            events.append("wait")
            raise RuntimeError("drain failed")

        def shutdown(self, *, wait: bool) -> None:
            events.append(("pool", wait))

    manager._pool = _Pool()
    manager.store = store
    manager._registered_regions = [0x10, 0x20, 0x30]

    def unregister(address: int) -> int:
        events.append(("unregister", address))
        if address == 0x20:
            raise RuntimeError("unregister raised")
        return -1 if address == 0x10 else 0

    store.unregister_buffer = unregister  # type: ignore[method-assign]

    def fail_close() -> None:
        events.append("close")
        raise RuntimeError("close failed")

    store.close = fail_close  # type: ignore[method-assign]

    with pytest.raises(BaseExceptionGroup) as error:
        manager.shutdown()

    assert len(error.value.exceptions) == 4
    assert events == [
        "wait",
        ("pool", True),
        ("unregister", 0x30),
        ("unregister", 0x20),
        ("unregister", 0x10),
        "close",
    ]
    assert manager.store is store
    assert manager._registered_regions == [0x10, 0x20]

    def unregister_retry(address: int) -> int:
        events.append(("unregister", address))
        return 0

    store.unregister_buffer = unregister_retry  # type: ignore[method-assign]
    store.close = lambda: events.append("close")  # type: ignore[method-assign]
    manager.shutdown()

    assert events[-3:] == [("unregister", 0x20), ("unregister", 0x10), "close"]
    assert manager.store is None
    assert manager._registered_regions == []


def test_manager_registers_each_pool_region_and_keeps_configured_threads(monkeypatch) -> None:
    from furiosa_opt_vllm.offload import mooncake

    calls: list[object] = []
    fail_registration: int | None = None

    class _Store:
        def register_buffer(self, address: int, size: int) -> int:
            calls.append(("register", address, size))
            return -1 if address == fail_registration else 0

        def unregister_buffer(self, address: int) -> int:
            calls.append(("unregister", address))
            return 0

        def close(self) -> None:
            calls.append("close")

    class _ThreadPool:
        def __init__(self, reads: int, writes: int, *, thread_name_prefix: str) -> None:
            calls.append(("threads", reads, writes, thread_name_prefix))

        def wait_idle(self) -> None:
            calls.append("wait")

        def shutdown(self, *, wait: bool) -> None:
            calls.append(("pool", wait))

    package = ModuleType("mooncake")
    package.__path__ = []  # type: ignore[attr-defined]
    store_module = ModuleType("mooncake.store")
    store_module.MooncakeDistributedStore = _Store  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mooncake", package)
    monkeypatch.setitem(sys.modules, "mooncake.store", store_module)
    monkeypatch.setattr(
        mooncake,
        "MooncakeStoreConfig",
        SimpleNamespace(load_from_config=lambda: object()),
    )
    monkeypatch.setattr(mooncake, "_setup_store", lambda *_args: object())
    monkeypatch.setattr(mooncake.host_pool, "get", lambda *_args: SimpleNamespace(cache=host))
    monkeypatch.setattr(mooncake, "DualQueueThreadPool", _ThreadPool)

    host = _HostBufferPool([b"a" * 8, b"b" * 8, b"c" * 8, b"d" * 8])
    host.regions = lambda: [(0x1000, 16), (0x3000, 16)]
    config = SimpleNamespace(
        model=SimpleNamespace(name="model", dtype="bf16"),
        kv_cache_layout="layout",
        cache=SimpleNamespace(tokens_per_hash=16, blocks_per_chunk=2),
        groups=(SimpleNamespace(group_id=0, tokens_per_block=16, layer_names=("layer.0",)),),
        worker_kv_bytes_per_block=16,
        parallel=SimpleNamespace(
            world_size=1,
            tp_size=1,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
        ),
        engine_id="engine-0",
    )
    spec = SimpleNamespace(
        config=config,
        blocks_per_chunk=2,
        num_chunks=2,
        extra_config={},
        kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
    )

    manager = FuriosaMooncakeTierManager(
        spec,
        memoryview(bytearray(128)).cast("B", shape=(4, 32)),
        "mooncake",
        n_read_threads=3,
        n_write_threads=5,
        preferred_segment="segment",
    )

    assert ("register", 0x1000, 16) in calls
    assert ("register", 0x3000, 16) in calls
    assert ("threads", 3, 5, "furiosa_vllm_mooncake") in calls
    manager.shutdown()
    assert calls[-5:] == [
        "wait",
        ("pool", True),
        ("unregister", 0x3000),
        ("unregister", 0x1000),
        "close",
    ]

    calls.clear()
    fail_registration = 0x3000
    with pytest.raises(RuntimeError, match="failed to register host region 0x3000"):
        FuriosaMooncakeTierManager(
            spec,
            memoryview(bytearray(128)).cast("B", shape=(4, 32)),
            "mooncake",
            n_read_threads=3,
            n_write_threads=5,
            preferred_segment="segment",
        )

    assert calls == [
        ("register", 0x1000, 16),
        ("register", 0x3000, 16),
        ("unregister", 0x1000),
        "close",
    ]


def test_cache_namespace_changes_with_model_or_explicit_revision() -> None:
    config = SimpleNamespace(
        model=SimpleNamespace(name="model-a", dtype="bfloat16"),
        kv_cache_layout="layout-a",
        cache=SimpleNamespace(tokens_per_hash=16, blocks_per_chunk=1),
        worker_kv_bytes_per_block=4096,
        groups=(SimpleNamespace(group_id=0, tokens_per_block=16, layer_names=("layers.0",)),),
        parallel=SimpleNamespace(world_size=1, tp_size=1, pp_size=1, pcp_size=1, dcp_size=1),
    )
    spec = SimpleNamespace(config=config)

    original = _namespace(spec, None)
    assert _namespace(spec, None) == original
    assert _namespace(spec, "checkpoint-sha-2") != original
    config.model.name = "model-b"
    assert _namespace(spec, None) != original

    with pytest.raises(TypeError, match="cache_prefix"):
        _namespace(spec, 2)  # type: ignore[arg-type]
