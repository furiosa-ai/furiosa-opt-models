"""NPU-backed vLLM filesystem checks that use engine pinned host pages."""

from __future__ import annotations

import gc
import os

import pytest

from furiosa_opt_vllm.decoder.cache.offload.file_io import CacheFileIO


@pytest.mark.feature("KV cache offloading")
@pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="O_DIRECT is Linux-specific")
def test_vllm_selected_o_direct_uses_engine_host_buffer_view(tmp_path, monkeypatch) -> None:
    import fcntl
    import math

    from vllm.v1.kv_offload.tiering.fs.io import probe_o_direct

    import furiosa_opt_vllm.decoder.cache.offload.file_io as file_io_module
    from furiosa_opt_models.cache_transfer import PagePool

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

    host = PagePool(page_bytes, 1)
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


@pytest.mark.feature("KV cache offloading")
@pytest.mark.xdist_group("native-page-routes")
def test_native_page_export_fences_dma_on_the_shared_allocation() -> None:
    from integrations.conftest import Device

    import furiosa_opt_models as engine
    from furiosa_opt_models.cache_transfer import PageCopies, PagePool

    with Device.open(1) as lease, lease.bind():
        device = engine.Device(engine.Placement.visible([0], range(8)))
        spec = engine.decoder.cache.Spec.Paged([0], 1, 16)
        cache = engine.decoder.Cache(spec, device, 2)
        host = PagePool(16, 2)
        copies = PageCopies([cache], device)
        try:
            with host.buffer(0).access():
                with pytest.raises(BufferError, match="export"):
                    copies.copy_out([(1, [(0, 1)])], host)
            copies.copy_out([(1, [(0, 1)])], host).wait()
        finally:
            copies.shutdown()
            del copies, host, cache, device
            _ = gc.collect()


@pytest.mark.feature("KV cache offloading")
@pytest.mark.xdist_group("native-page-routes")
def test_storage_pages_round_trip_multiple_native_cache_structures() -> None:
    from integrations.conftest import Device

    import furiosa_opt_models as engine
    from furiosa_opt_models.cache_transfer import PageCopies, PageLayout, PagePool

    with Device.open(1) as lease, lease.bind():
        device = engine.Device(engine.Placement.visible([0], range(8)))
        specs = [
            engine.decoder.cache.Spec.Paged([0], 1, 16),
            engine.decoder.cache.Spec.Paged([1], 1, 16, engine.decoder.cache.Window.Sliding(3)),
            engine.decoder.cache.Spec.Paged([2], 1, 16, engine.decoder.cache.Window.Chunked(3)),
            engine.decoder.cache.Spec.Recurrent([3], 16),
        ]
        caches = [engine.decoder.Cache(spec, device, 2) for spec in specs]
        layout = PageLayout.of(caches, 1)
        host = PagePool(layout.buffer_bytes, 2)
        copies = PageCopies(caches, device, layout=layout)
        route = [(1, [(group, 1) for group in range(len(caches))])]
        expected = bytes(range(layout.buffer_bytes))
        try:
            with host.buffer(1).access() as page:
                page[:] = expected
            copies.copy_in(route, host).wait()
            with host.buffer(1).access() as page:
                page[:] = bytes(layout.buffer_bytes)
            copies.copy_out(route, host).wait()
            with host.buffer(1).access() as page:
                assert bytes(page) == expected
        finally:
            copies.shutdown()
            del copies, host, caches, layout, device
            _ = gc.collect()


@pytest.mark.feature("KV cache offloading")
@pytest.mark.xdist_group("native-page-routes")
def test_native_page_routes_preserve_asymmetric_chip_layer_and_page_order() -> None:
    from integrations.conftest import Device

    import furiosa_opt_models as engine
    from furiosa_opt_models.cache_transfer import PageCopies, PagePool

    if len(Device.installed()) < 2:
        pytest.skip("asymmetric chip-order contract needs two RNGD chips")
    with Device.open(2) as lease, lease.bind():
        _ = gc.collect()
        device = engine.Device(engine.Placement.visible(range(2), range(8)))
        caches = [
            engine.decoder.Cache(engine.decoder.cache.Spec.Paged([3, 0], 1, 16), device, 4),
            engine.decoder.Cache(engine.decoder.cache.Spec.Recurrent([2], 16), device, 5),
        ]
        copies = PageCopies(caches, device)
        with pytest.raises(ValueError, match="distinct cache objects"):
            PageCopies([caches[0], caches[0]], device)
        host = PagePool(copies.layout.buffer_bytes, 4)
        witness = PagePool(32, 1)
        routes = [(2, [(1, 4), (0, 3)]), (0, [(0, 1), (1, 2)])]
        expected = {}
        try:
            for page_index, groups in routes:
                with host.buffer(page_index).access() as page:
                    for group, entry in groups:
                        for layer, (start, size) in zip(
                            caches[group].spec.layers,
                            copies.layout.layer_ranges[group],
                            strict=True,
                        ):
                            value = bytes(
                                (page_index * 67 + layer * 19 + chip * 41 + byte) % 251
                                for chip in range(2)
                                for byte in range(16)
                            )
                            page[start : start + size] = value
                            expected[group, layer, entry] = value
            copies.copy_in(routes, host).wait()
            # Read each device entry independently: a symmetric round trip could hide a
            # swapped chip/layer order in both the upload and download planner.
            for (group, layer, entry), value in expected.items():
                tensor = caches[group].layer(layer)
                assert tensor is not None
                device.to_host([(tensor[entry : entry + 1], witness.buffer(0).tensor)]).wait()
                with witness.buffer(0).access() as actual:
                    assert bytes(actual) == value
            restore = [(1, [(1, 2), (0, 1)]), (3, [(0, 3), (1, 4)])]
            copies.copy_out(restore, host).wait()
            for page_index, groups in restore:
                with host.buffer(page_index).access() as page:
                    for group, entry in groups:
                        for layer, (start, size) in zip(
                            caches[group].spec.layers,
                            copies.layout.layer_ranges[group],
                            strict=True,
                        ):
                            assert (
                                bytes(page[start : start + size]) == expected[group, layer, entry]
                            )
        finally:
            copies.shutdown()
            tensor = None
            del copies, host, witness, caches, device
            _ = gc.collect()
