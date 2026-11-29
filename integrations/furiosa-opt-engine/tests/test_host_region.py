from __future__ import annotations

import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Barrier
from typing import cast

import pytest

from furiosa_opt_engine import host_region as host_region_module
from furiosa_opt_engine.host_region import (
    HostRegionGroup,
    HostRegionView,
    host_buffer_region,
)


def _region_view(views: ExitStack, size: int) -> HostRegionView:
    slot = bytearray(size)
    region = host_buffer_region(slot)
    views.callback(region.release)
    return region


def test_host_region_group_registers_once_and_unregisters_on_close() -> None:
    with ExitStack() as views:
        registered = []
        unregistered = []
        region = _region_view(views, 64)
        group = HostRegionGroup(
            lambda address, size: registered.append((address, size)),
            unregistered.append,
        )

        group.register([region, region])
        group.register([region])
        group.close()

        assert registered == [(region.address, region.size)]
        assert unregistered == [region.address]
        with pytest.raises(RuntimeError, match="closed"):
            group.register([region])


def test_host_region_group_releases_bound_owner_after_close() -> None:
    class Owner:
        def __init__(self) -> None:
            self.group = HostRegionGroup(self.register, self.unregister)
            self.registered: list[tuple[int, int]] = []

        def register(self, address: int, size: int) -> None:
            self.registered.append((address, size))

        def unregister(self, address: int) -> None:
            self.registered[:] = [item for item in self.registered if item[0] != address]

    with ExitStack() as views:
        owner = Owner()
        owner_ref = weakref.ref(owner)
        group = owner.group
        group.register([_region_view(views, 64)])

        group.close()
        del owner

        assert owner_ref() is None


def test_host_region_group_keeps_allocation_without_holding_slot_access() -> None:
    class SlotPool:
        pass

    buffer = bytearray(64)
    allocation = SlotPool()
    owner_ref = weakref.ref(allocation)
    slot = memoryview(buffer)
    region = host_buffer_region(slot, keepalive=allocation)
    group = HostRegionGroup(lambda _address, _size: None, lambda _address: None)
    group.register([region])
    region.release()
    slot.release()
    del region, slot, allocation

    assert owner_ref() is not None
    buffer.extend(b"x")

    group.close()

    assert owner_ref() is None


def test_host_region_group_rejects_address_reuse_with_different_size() -> None:
    buffer = bytearray(64)
    owner = object()
    first = HostRegionView(memoryview(buffer), keepalive=owner)
    second = HostRegionView(memoryview(buffer)[:32], keepalive=owner)
    group = HostRegionGroup(lambda _address, _size: None, lambda _address: None)

    try:
        group.register([first])
        with pytest.raises(RuntimeError, match="reused with a different size"):
            group.register([second])
        group.close()
    finally:
        first.release()
        second.release()


def test_host_region_group_keeps_successful_prefix_after_later_failure() -> None:
    with ExitStack() as views:
        first = _region_view(views, 64)
        second = _region_view(views, 32)
        registered = []
        unregistered = []
        attempts = 0

        def register(address: int, size: int) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                raise RuntimeError("second registration failed")
            registered.append((address, size))

        group = HostRegionGroup(register, unregistered.append)
        with pytest.raises(RuntimeError, match="second registration failed"):
            group.register([first, second])

        group.register([first, second])
        group.close()

        assert registered == [
            (first.address, first.size),
            (second.address, second.size),
        ]
        assert set(unregistered) == {first.address, second.address}
        assert len(unregistered) == 2
        assert attempts == 3


def test_host_region_group_retains_owner_when_close_fails(monkeypatch) -> None:
    class Owner:
        def __init__(self) -> None:
            self.group = HostRegionGroup(lambda _address, _size: None, self.unregister)
            self.fail_once = True

        def unregister(self, _address: int) -> None:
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
        group = owner.group
        region = _region_view(views, 64)
        group.register([region])

        with pytest.raises(RuntimeError, match="failed to unregister 1 of 1"):
            group.close()
        assert retained == [group]
        del owner
        assert owner_ref() is not None

        group.close()
        assert owner_ref() is None
        assert retained == [group]


def test_host_region_group_rejects_nonviews() -> None:
    group = HostRegionGroup(
        lambda _address, _size: pytest.fail("registered an unborrowed region"),
        lambda _address: None,
    )

    with pytest.raises(TypeError, match="requires a live view"):
        group.register([cast(HostRegionView, object())])


def test_host_region_group_rejects_released_slot_views() -> None:
    with ExitStack() as views:
        region = _region_view(views, 64)
        region.release()
        group = HostRegionGroup(lambda _address, _size: None, lambda _address: None)

        with pytest.raises(RuntimeError, match="released host region"):
            group.register([region])


def test_host_region_group_retries_failed_registration() -> None:
    with ExitStack() as views:
        attempts = 0
        region = _region_view(views, 64)

        def register(_address: int, _size: int) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("transient registration failure")

        group = HostRegionGroup(register, lambda _address: None)
        with pytest.raises(RuntimeError, match="transient"):
            group.register([region])

        group.register([region])
        group.close()
        assert attempts == 2


def test_host_region_group_serializes_concurrent_first_use() -> None:
    with ExitStack() as views:
        calls = []
        barrier = Barrier(3)
        region = _region_view(views, 64)
        group = HostRegionGroup(
            lambda address, size: calls.append((address, size)), lambda _address: None
        )

        def register() -> None:
            barrier.wait()
            group.register([region])

        with ThreadPoolExecutor(max_workers=2) as executor:
            first = executor.submit(register)
            second = executor.submit(register)
            barrier.wait()
            first.result()
            second.result()

        group.close()
        assert calls == [(region.address, region.size)]


def test_host_region_group_close_attempts_all_regions_and_can_retry(monkeypatch) -> None:
    retained: list[object] = []
    monkeypatch.setattr(
        host_region_module, "retain_until_exit", lambda owner, _regions=(): retained.append(owner)
    )

    with ExitStack() as views:
        regions = [_region_view(views, 64), _region_view(views, 128)]
        failures = {regions[0].address}
        attempted = []

        def unregister(address: int) -> None:
            attempted.append(address)
            if address in failures:
                failures.remove(address)
                raise RuntimeError(f"cannot unregister {address:#x}")

        group = HostRegionGroup(lambda _address, _size: None, unregister)
        group.register(regions)

        with pytest.raises(RuntimeError, match="failed to unregister 1 of 2"):
            group.close()
        group.close()

        assert attempted == [
            regions[1].address,
            regions[0].address,
            regions[0].address,
        ]
        assert retained == [group]


def test_host_region_group_reports_total_regions_when_all_unregistration_fails(
    monkeypatch,
) -> None:
    retained: list[object] = []
    monkeypatch.setattr(
        host_region_module, "retain_until_exit", lambda owner, _regions=(): retained.append(owner)
    )

    with ExitStack() as views:

        def fail_unregister(address: int) -> None:
            raise RuntimeError(hex(address))

        group = HostRegionGroup(lambda _address, _size: None, fail_unregister)
        group.register([_region_view(views, 64), _region_view(views, 64)])

        with pytest.raises(RuntimeError, match="failed to unregister 2 of 2"):
            group.close()
        assert retained == [group]


def test_host_buffer_region_keeps_buffer_owner_alive() -> None:
    slot = bytearray(b"page")
    region = host_buffer_region(slot)

    import ctypes

    assert ctypes.string_at(region.address, region.size) == b"page"
    with pytest.raises(BufferError):
        slot.extend(b"x")

    region.release()
    slot.extend(b"x")
    assert slot == b"pagex"


def test_host_buffer_region_releases_view_after_exception() -> None:
    slot = bytearray(b"page")

    with pytest.raises(RuntimeError, match="operation failed"):
        with ExitStack() as cleanup:
            region = host_buffer_region(slot)
            cleanup.callback(region.release)
            raise RuntimeError("operation failed")

    slot.extend(b"x")
    assert slot == b"pagex"


def test_host_buffer_region_borrows_hostpool_access_view() -> None:
    class _FakeHostPool:
        def __init__(self) -> None:
            self.buffer = bytearray(b"page")
            self.access_calls = 0

        def access(self, _index: int) -> memoryview:
            self.access_calls += 1
            return memoryview(self.buffer)

    cache = _FakeHostPool()
    slot = cache.access(0)

    region = host_buffer_region(slot, keepalive=cache)
    assert region.size == 4
    assert cache.access_calls == 1
    with pytest.raises(BufferError):
        cache.buffer.extend(b"x")
    region.release()

    slot.release()
    cache.buffer.extend(b"x")
