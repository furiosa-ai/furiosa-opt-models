from __future__ import annotations

import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Barrier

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


def _allocation(address: int, size: int) -> tuple[int, int]:
    return (address, size)


def test_host_region_group_registers_once_and_unregisters_on_close() -> None:
    registered = []
    unregistered = []
    region = _allocation(0x1000, 64)
    owner = object()
    group = HostRegionGroup(
        lambda address, size: registered.append((address, size)),
        unregistered.append,
    )

    group.register([region, region], owner)
    group.register([region], owner)
    group.close()

    assert registered == [region]
    assert unregistered == [region[0]]
    with pytest.raises(RuntimeError, match="closed"):
        group.register([region], owner)


def test_host_region_group_releases_bound_owner_after_close() -> None:
    class Owner:
        def __init__(self) -> None:
            self.group = HostRegionGroup(self.register, self.unregister)
            self.registered: list[tuple[int, int]] = []

        def register(self, address: int, size: int) -> None:
            self.registered.append((address, size))

        def unregister(self, address: int) -> None:
            self.registered[:] = [item for item in self.registered if item[0] != address]

    owner = Owner()
    owner_ref = weakref.ref(owner)
    group = owner.group
    group.register([_allocation(0x1000, 64)], owner)

    group.close()
    del owner

    assert owner_ref() is None


def test_host_region_group_keeps_allocation_without_holding_slot_access() -> None:
    class SlotPool:
        pass

    allocation = SlotPool()
    owner_ref = weakref.ref(allocation)
    group = HostRegionGroup(lambda _address, _size: None, lambda _address: None)
    group.register([_allocation(0x1000, 64)], allocation)
    del allocation

    assert owner_ref() is not None

    group.close()

    assert owner_ref() is None


def test_host_region_group_rejects_address_reuse_with_different_size() -> None:
    owner = object()
    first = _allocation(0x1000, 64)
    second = _allocation(0x1000, 32)
    group = HostRegionGroup(lambda _address, _size: None, lambda _address: None)

    group.register([first], owner)
    with pytest.raises(RuntimeError, match="reused with a different size"):
        group.register([second], owner)
    group.close()


def test_host_region_group_keeps_successful_prefix_after_later_failure() -> None:
    first = _allocation(0x1000, 64)
    second = _allocation(0x2000, 32)
    registered = []
    unregistered = []
    attempts = 0
    owner = object()

    def register(address: int, size: int) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise RuntimeError("second registration failed")
        registered.append((address, size))

    group = HostRegionGroup(register, unregistered.append)
    with pytest.raises(RuntimeError, match="second registration failed"):
        group.register([first, second], owner)

    group.register([first, second], owner)
    group.close()

    assert registered == [first, second]
    assert set(unregistered) == {first[0], second[0]}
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

    owner = Owner()
    owner_ref = weakref.ref(owner)
    group = owner.group
    group.register([_allocation(0x1000, 64)], owner)

    with pytest.raises(RuntimeError, match="failed to unregister 1 of 1"):
        group.close()
    assert retained == [group]
    del owner
    assert owner_ref() is not None

    group.close()
    assert owner_ref() is None
    assert retained == [group]


def test_host_region_group_rejects_invalid_allocations_and_missing_owner() -> None:
    group = HostRegionGroup(
        lambda _address, _size: pytest.fail("registered an unborrowed region"),
        lambda _address: None,
    )

    with pytest.raises(ValueError, match="valid address and size"):
        group.register([object()], object())
    with pytest.raises(ValueError, match="valid address and size"):
        group.register([_allocation(0, 64)], object())
    with pytest.raises(ValueError, match="require an owner"):
        group.register([_allocation(0x1000, 64)], None)


def test_host_region_group_retries_failed_registration() -> None:
    attempts = 0
    region = _allocation(0x1000, 64)

    def register(_address: int, _size: int) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient registration failure")

    group = HostRegionGroup(register, lambda _address: None)
    with pytest.raises(RuntimeError, match="transient"):
        group.register([region], object())

    group.register([region], object())
    group.close()
    assert attempts == 2


def test_host_region_group_serializes_concurrent_first_use() -> None:
    calls = []
    barrier = Barrier(3)
    region = _allocation(0x1000, 64)
    owner = object()
    group = HostRegionGroup(
        lambda address, size: calls.append((address, size)), lambda _address: None
    )

    def register() -> None:
        barrier.wait()
        group.register([region], owner)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(register)
        second = executor.submit(register)
        barrier.wait()
        first.result()
        second.result()

    group.close()
    assert calls == [region]


def test_host_region_group_close_attempts_all_regions_and_can_retry(monkeypatch) -> None:
    retained: list[object] = []
    monkeypatch.setattr(
        host_region_module, "retain_until_exit", lambda owner, _regions=(): retained.append(owner)
    )

    regions = [_allocation(0x1000, 64), _allocation(0x2000, 128)]
    failures = {regions[0][0]}
    attempted = []

    def unregister(address: int) -> None:
        attempted.append(address)
        if address in failures:
            failures.remove(address)
            raise RuntimeError(f"cannot unregister {address:#x}")

    group = HostRegionGroup(lambda _address, _size: None, unregister)
    group.register(regions, object())

    with pytest.raises(RuntimeError, match="failed to unregister 1 of 2"):
        group.close()
    group.close()

    assert attempted == [regions[1][0], regions[0][0], regions[0][0]]
    assert retained == [group]


def test_host_region_group_reports_total_regions_when_all_unregistration_fails(
    monkeypatch,
) -> None:
    retained: list[object] = []
    monkeypatch.setattr(
        host_region_module, "retain_until_exit", lambda owner, _regions=(): retained.append(owner)
    )

    def fail_unregister(address: int) -> None:
        raise RuntimeError(hex(address))

    group = HostRegionGroup(lambda _address, _size: None, fail_unregister)
    group.register([_allocation(0x1000, 64), _allocation(0x2000, 64)], object())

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
