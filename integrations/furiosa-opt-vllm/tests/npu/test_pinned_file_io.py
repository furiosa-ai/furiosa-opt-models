"""NPU-backed vLLM filesystem checks that use engine pinned host pages."""

from __future__ import annotations

import os

import pytest

from furiosa_opt_vllm.offload.file_io import CacheFileIO


@pytest.mark.feature("KV cache offloading")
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
