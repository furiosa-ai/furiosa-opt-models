from __future__ import annotations

import pytest


def test_sglang_file_backend_keeps_inline_default_and_closes_configured_pools() -> None:
    import threading

    torch = pytest.importorskip("torch")
    pytest.importorskip("sglang")
    from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

    from furiosa_opt_sglang.decoder.cache.offload.storage import FuriosaHiCacheFile, _io_executor

    class HostPool:
        page_size = 1

    backend = FuriosaHiCacheFile.__new__(FuriosaHiCacheFile)
    backend.registered_pools = {PoolName.KV: HostPool()}
    caller = threading.get_ident()
    workers = []

    def read_page(_name: object, key: str, _pool: object, _index: int) -> bool:
        workers.append(threading.get_ident())
        return key in {"a", "b"}

    transfer = PoolTransfer(
        name=PoolName.KV,
        keys=["a", "b"],
        host_indices=torch.tensor([0, 1]),
    )
    assert _io_executor({}, "n_read_threads", "test") is None
    assert backend._batch_io_v2([transfer], read_page, None) == {PoolName.KV: [True, True]}
    assert workers == [caller, caller]

    backend._read_io = _io_executor({"n_read_threads": 2}, "n_read_threads", "test")
    backend._write_io = None
    read_pool = backend._read_io
    assert read_pool is not None
    barrier = threading.Barrier(2)
    workers.clear()

    def concurrent_read(_name: object, _key: str, _pool: object, _index: int) -> bool:
        barrier.wait(timeout=2)
        workers.append(threading.get_ident())
        return True

    assert backend._batch_io_v2([transfer], concurrent_read, read_pool) == {
        PoolName.KV: [True, True]
    }
    assert len(set(workers)) == 2
    backend.close()
    assert read_pool._shutdown


def test_failed_load_submission_publishes_a_failed_decoder_fence(monkeypatch) -> None:
    from contextlib import nullcontext
    from threading import Lock
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from furiosa_opt_sglang.decoder.cache import Cache
    from furiosa_opt_sglang.decoder.cache.offload import transfer

    class Lane:
        def __init__(self, _name):
            pass

        def submit(self, _operation):
            raise RuntimeError("queue submission failed")

        def shutdown(self):
            pass

    monkeypatch.setattr(transfer, "_TransferLane", Lane)
    monkeypatch.setattr(
        transfer, "device_module", SimpleNamespace(Event=Mock, stream=lambda _stream: nullcontext())
    )
    monkeypatch.setattr(transfer, "make_timing_event_pair", lambda: (Mock(), Mock(), False))
    native = SimpleNamespace(
        io_backend="kernel",
        device_to_host_stream=object(),
        host_to_device_stream=object(),
        _start_event=lambda _event: Mock(),
    )
    cache = Cache.__new__(Cache)
    cache._hicache_load_lock = Lock()
    cache._latest_hicache_load_operation = None
    engine = transfer.AsyncL2TransferEngine(native)
    move = SimpleNamespace(
        host_pool=object(),
        device_pool=cache,
        host_indices=torch.tensor([0]),
        device_indices=torch.tensor([0]),
    )
    move._replace = lambda **values: SimpleNamespace(**(vars(move) | values))
    with pytest.raises(RuntimeError, match="queue submission failed"):
        engine.submit_host_to_device([move], transfer_layer_id_max=1)
    assert cache._latest_hicache_load_operation.done()
    with pytest.raises(RuntimeError, match="cache DMA failed"):
        cache.wait_for_hicache_load(0)
    engine.shutdown()


def test_shutdown_reports_completed_failures_without_event_queries() -> None:
    from threading import Lock
    from types import SimpleNamespace

    from furiosa_opt_sglang.decoder.cache.offload import transfer

    engine = transfer.AsyncL2TransferEngine.__new__(transfer.AsyncL2TransferEngine)
    engine._lock = Lock()
    engine._closed = False
    engine._operations = set()
    engine._failures = []
    engine._device_to_host_lane = SimpleNamespace(shutdown=lambda: None)
    engine._host_to_device_lane = SimpleNamespace(shutdown=lambda: None)
    from unittest.mock import Mock

    operation = Mock(_failure=RuntimeError("layer completion failed"))
    # _forget only needs membership removal and the retained terminal failure.
    engine._forget(operation)
    with pytest.raises(RuntimeError, match="layer completion failed"):
        engine.shutdown()


def test_file_native_factory_reads_configured_worker_counts(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.mem_cache.hicache_storage import HiCacheFile
    from sglang.srt.mem_cache.storage.backend_factory import StorageBackendFactory

    monkeypatch.setattr(HiCacheFile, "__init__", lambda self, config: None)
    config = SimpleNamespace(
        extra_config={
            "backend_name": "furiosa_file",
            "module_path": "furiosa_opt_sglang.decoder.cache.offload.storage",
            "class_name": "FuriosaHiCacheFile",
            "n_read_threads": 2,
            "n_write_threads": 3,
        }
    )
    backend = StorageBackendFactory.create_backend("dynamic", config, None)
    try:
        assert backend._read_io._max_workers == 2
        assert backend._write_io._max_workers == 3
    finally:
        backend.close()


def test_completed_reservations_release_prior_request_history():
    import gc
    import weakref
    from threading import Lock

    import torch

    from furiosa_opt_sglang.decoder.cache.offload.adapter import Host

    host = Host.__new__(Host)
    host.page_size = 2
    host.page_num = 1
    host._host_page_locks = [Lock()]
    host._host_page_copies = [[]]
    references = []
    for _ in range(20):
        reservation = host.reserve_async_copy_batch([torch.tensor([0, 1])], writes_host=False)
        reservation.wait_dependencies()
        assert reservation.dependencies == []
        reservation.finish(None)
        references.append(weakref.ref(reservation))
    gc.collect()
    assert all(reference() is None for reference in references[:-1])
    assert host._host_page_copies == [[(False, reservation)]]


def test_completion_query_rechecks_failure_published_with_ready():
    from types import SimpleNamespace

    from furiosa_opt_sglang.decoder.cache.offload import transfer

    result = transfer._TransferResult()

    def completed():
        result.fail(RuntimeError("published at completion"))
        return True

    operation = SimpleNamespace(result=result, done=completed)
    event = transfer._CompletionEvent(SimpleNamespace(query=lambda: True), operation)
    with pytest.raises(RuntimeError, match="cache DMA failed") as error:
        event.query()
    assert str(error.value.__cause__) == "published at completion"
