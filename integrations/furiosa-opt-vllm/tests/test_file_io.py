from __future__ import annotations

import os

import pytest

from furiosa_opt_vllm.offload.file_io import CacheFileIO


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


@pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="O_DIRECT is Linux-specific")
def test_o_direct_alignment_uses_offset_alignment_for_each_vector(tmp_path, monkeypatch) -> None:
    file_io = CacheFileIO(use_direct=True)
    path = tmp_path / "cache.bin"
    file_io.prepare(str(path), 16, 1)
    monkeypatch.setattr(file_io, "_direct_alignment", lambda _path: (8, 16))

    opened = []
    original_open = os.open

    def observe_open(path, flags, *args, **kwargs):
        opened.append(flags)
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", observe_open)
    file_io.writev_at(str(path), 0, [bytearray(b"12345678")])

    assert not any(flags & os.O_DIRECT for flags in opened)
    assert path.read_bytes() == b"12345678" + bytes(8)


@pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="O_DIRECT is Linux-specific")
def test_o_direct_alignment_error_retries_original_buffered_vectors(tmp_path, monkeypatch) -> None:
    import errno
    import mmap

    import furiosa_opt_vllm.offload.file_io as file_io_module

    file_io = CacheFileIO(use_direct=True)
    path = tmp_path / "cache.bin"
    file_io.prepare(str(path), 16, 1)
    monkeypatch.setattr(file_io, "_direct_alignment", lambda _path: (8, 8))
    observed_open_flags = []
    direct_attempts = []
    original_open = os.open
    original_transfer = file_io_module._transfer_once

    def observe_open(path, flags, *args, **kwargs):
        observed_open_flags.append(flags)
        # Model successful O_DIRECT descriptor selection even on filesystems that reject it.
        return original_open(path, flags & ~os.O_DIRECT, *args, **kwargs)

    def reject_direct(descriptor, offset, views, *, writing):
        if os.O_DIRECT and observed_open_flags[-1] & os.O_DIRECT:
            direct_attempts.append(True)
            raise OSError(errno.EINVAL, "test direct-I/O rejection")
        return original_transfer(descriptor, offset, views, writing=writing)

    monkeypatch.setattr(os, "open", observe_open)
    monkeypatch.setattr(file_io_module, "_transfer_once", reject_direct)
    with mmap.mmap(-1, mmap.PAGESIZE) as region:
        source = memoryview(region)[:16]
        try:
            source[:] = b"aligned-buffer!!"
            file_io.writev_at(str(path), 0, [source])
        finally:
            source.release()

    assert direct_attempts == [True]
    assert any(flags & os.O_DIRECT for flags in observed_open_flags)
    assert any(not flags & os.O_DIRECT for flags in observed_open_flags)
    assert path.read_bytes() == b"aligned-buffer!!"


@pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="O_DIRECT is Linux-specific")
def test_vllm_selected_o_direct_uses_engine_host_buffer_view(tmp_path, monkeypatch) -> None:
    import fcntl
    import math

    from vllm.v1.kv_offload.tiering.fs.io import probe_o_direct

    import furiosa_opt_engine as engine
    import furiosa_opt_vllm.offload.file_io as file_io_module

    if not probe_o_direct(str(tmp_path)):
        pytest.skip("vLLM filesystem probe selects buffered I/O on this filesystem")

    path = tmp_path / "cache.bin"
    file_io = CacheFileIO(use_direct=True)
    path.touch()
    memory_alignment, offset_alignment = file_io._direct_alignment(str(path))
    page_bytes = math.lcm(64 * 1024, memory_alignment, offset_alignment)
    if page_bytes > 64 * 1024 * 1024:
        pytest.skip("filesystem direct-I/O alignment exceeds HostBufferPool page limit")
    path.unlink()
    file_io.prepare(str(path), page_bytes, 1)

    host = engine.HostBufferPool(page_bytes, 1)
    direct_attempts = 0
    original_transfer = file_io_module._transfer_once

    def observe_direct(descriptor, offset, views, *, writing):
        nonlocal direct_attempts
        if fcntl.fcntl(descriptor, fcntl.F_GETFL) & os.O_DIRECT:
            direct_attempts += 1
        return original_transfer(descriptor, offset, views, writing=writing)

    monkeypatch.setattr(file_io_module, "_transfer_once", observe_direct)
    expected = bytes(index % 251 for index in range(page_bytes))
    with host.buffer(0).access() as page:
        page[:] = expected
        direct_compatible = file_io._direct_compatible(str(path), 0, [page])
        assert direct_compatible, "engine host page does not meet the probed O_DIRECT alignment"
        file_io.writev_at(str(path), 0, [page])
        page[:] = bytes(page_bytes)
        file_io.readv_at(str(path), 0, [page])
        assert bytes(page) == expected

    assert direct_attempts == 2
