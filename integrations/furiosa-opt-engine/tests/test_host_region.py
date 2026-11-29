from __future__ import annotations

import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Barrier
from typing import cast

import pytest

from furiosa_opt_engine import _host_region as host_region_module
from furiosa_opt_engine._host_region import (
    HostRegion,
    HostRegionRegistrar,
    HostRegionView,
    host_slot_region,
)


def _region_view(views: ExitStack, size: int) -> HostRegionView:
    return views.enter_context(host_slot_region(bytearray(size)))


def test_host_region_registrar_registers_once_and_unregisters_on_close() -> None:
    with ExitStack() as views:
        registered = []
        unregistered = []
        region = _region_view(views, 64)
        registrar = HostRegionRegistrar(registered.append, unregistered.append)

        registrar.register([region, region])
        registrar.register([region])
        registrar.close()

        assert registered == [region.region]
        assert unregistered == [region.region]
        with pytest.raises(RuntimeError, match="closed"):
            registrar.register([region])


def test_host_region_registrar_releases_bound_owner_after_close() -> None:
    class Owner:
        def __init__(self) -> None:
            self.registrar = HostRegionRegistrar(self.register, self.unregister)
            self.registered: list[HostRegion] = []

        def register(self, region: HostRegion) -> None:
            self.registered.append(region)

        def unregister(self, region: HostRegion) -> None:
            self.registered.remove(region)

    with ExitStack() as views:
        owner = Owner()
        owner_ref = weakref.ref(owner)
        registrar = owner.registrar
        registrar.register([_region_view(views, 64)])

        registrar.close()
        del owner

        assert owner_ref() is None


def test_host_region_registrar_keeps_slot_owner_until_unregistration() -> None:
    class SlotPool:
        pass

    buffer = bytearray(64)
    slot_owner = SlotPool()
    owner_ref = weakref.ref(slot_owner)
    region = HostRegionView(memoryview(buffer), keepalive=slot_owner)
    registrar = HostRegionRegistrar(lambda _region: None, lambda _region: None)
    registrar.register([region])
    region.release()
    del region, slot_owner

    assert owner_ref() is not None

    registrar.close()

    assert owner_ref() is None


def test_host_region_registrar_rejects_address_reuse_with_different_size() -> None:
    buffer = bytearray(64)
    owner = object()
    first = HostRegionView(memoryview(buffer), keepalive=owner)
    second = HostRegionView(memoryview(buffer)[:32], keepalive=owner)
    registrar = HostRegionRegistrar(lambda _region: None, lambda _region: None)

    try:
        registrar.register([first])
        with pytest.raises(RuntimeError, match="reused with a different size"):
            registrar.register([second])
        registrar.close()
    finally:
        first.release()
        second.release()


def test_host_region_registrar_keeps_successful_prefix_after_later_failure() -> None:
    with ExitStack() as views:
        first = _region_view(views, 64)
        second = _region_view(views, 32)
        registered = []
        unregistered = []
        attempts = 0

        def register(region) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                raise RuntimeError("second registration failed")
            registered.append(region)

        registrar = HostRegionRegistrar(register, unregistered.append)
        with pytest.raises(RuntimeError, match="second registration failed"):
            registrar.register([first, second])

        registrar.register([first, second])
        registrar.close()

        assert registered == [first.region, second.region]
        assert set(unregistered) == {first.region, second.region}
        assert len(unregistered) == 2
        assert attempts == 3


def test_host_region_registrar_retains_owner_when_close_fails(monkeypatch) -> None:
    class Owner:
        def __init__(self) -> None:
            self.registrar = HostRegionRegistrar(lambda _region: None, self.unregister)
            self.fail_once = True

        def unregister(self, _region: HostRegion) -> None:
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("temporary unregistration failure")

    retained: list[object] = []
    monkeypatch.setattr(
        host_region_module, "retain_until_exit", lambda owner, _regions=(): retained.append(owner)
    )

    with ExitStack() as views:
        owner = Owner()
        owner_ref = weakref.ref(owner)
        registrar = owner.registrar
        region = _region_view(views, 64)
        registrar.register([region])

        with pytest.raises(RuntimeError, match="failed to unregister 1 of 1"):
            registrar.close()
        assert retained == [registrar]
        del owner
        assert owner_ref() is not None

        registrar.close()
        assert owner_ref() is None
        assert retained == [registrar]


def test_host_region_registrar_rejects_address_only_records() -> None:
    registrar = HostRegionRegistrar(
        lambda _region: pytest.fail("registered an unborrowed region"), lambda _region: None
    )

    with pytest.raises(TypeError, match="requires a live view"):
        registrar.register([cast(HostRegionView, HostRegion(0x1000, 64))])


def test_host_region_registrar_rejects_released_slot_views() -> None:
    with ExitStack() as views:
        region = _region_view(views, 64)
        region.release()
        registrar = HostRegionRegistrar(lambda _region: None, lambda _region: None)

        with pytest.raises(RuntimeError, match="released host region"):
            registrar.register([region])


def test_host_region_registrar_retries_failed_registration() -> None:
    with ExitStack() as views:
        attempts = 0
        region = _region_view(views, 64)

        def register(_region: HostRegion) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("transient registration failure")

        registrar = HostRegionRegistrar(register, lambda _region: None)
        with pytest.raises(RuntimeError, match="transient"):
            registrar.register([region])

        registrar.register([region])
        registrar.close()
        assert attempts == 2


def test_host_region_registrar_serializes_concurrent_first_use() -> None:
    with ExitStack() as views:
        calls = []
        barrier = Barrier(3)
        region = _region_view(views, 64)
        registrar = HostRegionRegistrar(calls.append, lambda _region: None)

        def register() -> None:
            barrier.wait()
            registrar.register([region])

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(register)
            second = executor.submit(register)
            barrier.wait()
            first.result()
            second.result()

        registrar.close()
        assert calls == [region.region]


def test_host_region_registrar_close_attempts_all_regions_and_can_retry(monkeypatch) -> None:
    retained: list[object] = []
    monkeypatch.setattr(
        host_region_module, "retain_until_exit", lambda owner, _regions=(): retained.append(owner)
    )

    with ExitStack() as views:
        regions = [_region_view(views, 64), _region_view(views, 128)]
        failures = {regions[0].region.address}
        attempted = []

        def unregister(region: HostRegion) -> None:
            attempted.append(region.address)
            if region.address in failures:
                failures.remove(region.address)
                raise RuntimeError(f"cannot unregister {region.address:#x}")

        registrar = HostRegionRegistrar(lambda _region: None, unregister)
        registrar.register(regions)

        with pytest.raises(RuntimeError, match="failed to unregister 1 of 2"):
            registrar.close()
        registrar.close()

        assert attempted == [
            regions[1].region.address,
            regions[0].region.address,
            regions[0].region.address,
        ]
        assert retained == [registrar]


def test_host_region_registrar_reports_total_regions_when_all_unregistration_fails(
    monkeypatch,
) -> None:
    retained: list[object] = []
    monkeypatch.setattr(
        host_region_module, "retain_until_exit", lambda owner, _regions=(): retained.append(owner)
    )

    with ExitStack() as views:

        def fail_unregister(region: HostRegion) -> None:
            raise RuntimeError(hex(region.address))

        registrar = HostRegionRegistrar(lambda _region: None, fail_unregister)
        registrar.register([_region_view(views, 64), _region_view(views, 64)])

        with pytest.raises(RuntimeError, match="failed to unregister 2 of 2"):
            registrar.close()
        assert retained == [registrar]


def test_host_slot_region_keeps_buffer_owner_alive() -> None:
    slot = bytearray(b"page")

    with host_slot_region(slot) as region:
        import ctypes

        assert ctypes.string_at(region.region.address, region.region.size) == b"page"
        with pytest.raises(BufferError):
            slot.extend(b"x")

    slot.extend(b"x")
    assert slot == b"pagex"


def test_host_slot_region_releases_view_after_exception() -> None:
    slot = bytearray(b"page")

    with pytest.raises(RuntimeError, match="operation failed"):
        with host_slot_region(slot):
            raise RuntimeError("operation failed")

    slot.extend(b"x")
    assert slot == b"pagex"


def test_host_slot_region_borrows_hostpool_access_view() -> None:
    class _FakeHostPool:
        def __init__(self) -> None:
            self.buffer = bytearray(b"page")
            self.access_calls = 0

        def access(self, _index: int) -> memoryview:
            self.access_calls += 1
            return memoryview(self.buffer)

    cache = _FakeHostPool()
    slot = cache.access(0)

    with host_slot_region(slot) as region:
        assert region.region.size == 4
        assert cache.access_calls == 1
        with pytest.raises(BufferError):
            cache.buffer.extend(b"x")

    slot.release()
    cache.buffer.extend(b"x")
