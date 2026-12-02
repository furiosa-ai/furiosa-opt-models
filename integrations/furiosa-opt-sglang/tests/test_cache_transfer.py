from __future__ import annotations

import os

import pytest

from furiosa_opt_engine.cache_file import CacheFileIO


def test_cache_file_round_trips_a_page(tmp_path) -> None:
    file_io = CacheFileIO()
    source = bytearray(index % 251 for index in range(5003))
    destination = bytearray(len(source))
    path = tmp_path / "cache.bin"

    file_io.write(str(path), source)
    file_io.read(str(path), destination)

    assert destination == source
    assert path.stat().st_size == len(source)


def test_vectored_ranges_preserve_offsets_and_use_original_buffers(tmp_path, monkeypatch) -> None:
    file_io = CacheFileIO()
    path = tmp_path / "cache.bin"
    file_io.prepare(str(path), 4, 4, file_bytes=16)
    sources = [bytearray(b"ab"), bytearray(b"cd"), bytearray(b"ef"), bytearray(b"gh")]
    destinations = [bytearray(2) for _ in sources]
    opened = []
    original_open = os.open
    original_pwritev = os.pwritev
    original_preadv = os.preadv

    def observe_open(path, flags, *args, **kwargs):
        opened.append(flags)
        return original_open(path, flags, *args, **kwargs)

    def observe_pwritev(fd, vectors, offset):
        assert all(vector.obj in sources for vector in vectors)
        return original_pwritev(fd, vectors, offset)

    def observe_preadv(fd, vectors, offset):
        assert all(vector.obj in destinations for vector in vectors)
        return original_preadv(fd, vectors, offset)

    monkeypatch.setattr(os, "open", observe_open)
    monkeypatch.setattr(os, "pwritev", observe_pwritev)
    monkeypatch.setattr(os, "preadv", observe_preadv)

    file_io.writev_at_many(
        str(path),
        ((0, sources[:2]), (8, sources[2:])),
    )
    file_io.readv_at_many(
        str(path),
        ((0, destinations[:2]), (8, destinations[2:])),
    )

    assert [bytes(view) for view in destinations] == [b"ab", b"cd", b"ef", b"gh"]
    assert path.read_bytes() == b"abcd" + bytes(4) + b"efgh" + bytes(4)
    assert len(opened) == 2


def test_vectored_io_retries_partial_syscalls_without_copy(tmp_path, monkeypatch) -> None:
    file_io = CacheFileIO()
    path = tmp_path / "cache.bin"
    source = [bytearray(b"abcdef"), bytearray(b"ghijkl")]
    destination = [bytearray(6), bytearray(6)]
    original_pwritev = os.pwritev
    original_preadv = os.preadv
    observed_sources = []
    observed_destinations = []

    def partial(vectors, limit):
        result = []
        remaining = limit
        for vector in vectors:
            if remaining == 0:
                break
            size = min(len(vector), remaining)
            result.append(vector[:size])
            remaining -= size
        return result

    def short_pwritev(fd, vectors, offset):
        observed_sources.extend(vector.obj for vector in vectors)
        short_vectors = partial(vectors, 3)
        try:
            return original_pwritev(fd, short_vectors, offset)
        finally:
            for vector in short_vectors:
                vector.release()

    def short_preadv(fd, vectors, offset):
        observed_destinations.extend(vector.obj for vector in vectors)
        short_vectors = partial(vectors, 3)
        try:
            return original_preadv(fd, short_vectors, offset)
        finally:
            for vector in short_vectors:
                vector.release()

    monkeypatch.setattr(os, "pwritev", short_pwritev)
    monkeypatch.setattr(os, "preadv", short_preadv)
    file_io.prepare(str(path), 12, 1)
    file_io.writev_at(str(path), 0, source)
    file_io.readv_at(str(path), 0, destination)

    assert path.read_bytes() == b"abcdefghijkl"
    assert [bytes(view) for view in destination] == [b"abcdef", b"ghijkl"]
    assert set(map(id, observed_sources)) == set(map(id, source))
    assert set(map(id, observed_destinations)) == set(map(id, destination))


def test_short_reads_and_writes_report_errors(tmp_path, monkeypatch) -> None:
    file_io = CacheFileIO()
    empty = tmp_path / "empty.bin"
    empty.touch()

    with pytest.raises(OSError, match="short read"):
        file_io.read(str(empty), bytearray(4))

    monkeypatch.setattr(os, "pwritev", lambda _fd, _vectors, _offset: 0)
    path = tmp_path / "short-write.bin"
    with pytest.raises(OSError, match="short write"):
        file_io.write(str(path), bytearray(b"data"))
    assert not path.exists()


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
