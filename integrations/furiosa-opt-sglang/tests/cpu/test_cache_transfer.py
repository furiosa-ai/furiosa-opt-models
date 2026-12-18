from __future__ import annotations

import pytest


def test_sglang_file_backend_keeps_inline_default_and_closes_configured_pools() -> None:
    import threading

    torch = pytest.importorskip("torch")
    pytest.importorskip("sglang")
    from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

    from furiosa_opt_sglang.storage import FuriosaHiCacheFile, _io_executor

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
