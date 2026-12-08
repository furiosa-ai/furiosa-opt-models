from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from typing import cast

import pytest

from furiosa_opt_engine import cache_transfer as cache_transfer_module
from furiosa_opt_engine import host_region
from furiosa_opt_engine.cache_transfer import (
    HostStaging,
    HostStagingCopy,
    HostStagingGroup,
    HostStagingLayerLayout,
    HostStagingLayout,
    HostStagingPages,
    StagingPageAllocator,
)
from furiosa_opt_engine.host_region import HostRegionView


def test_host_region_view_requires_an_allocation_owner() -> None:
    view = memoryview(bytearray(64))
    try:
        with pytest.raises(ValueError, match="require an allocation owner"):
            HostRegionView(view, keepalive=None)
    finally:
        view.release()


def test_host_region_view_metadata_is_read_only() -> None:
    view = HostRegionView(memoryview(bytearray(64)), keepalive=object())
    try:
        for name, value in (("address", 0x1000), ("size", 1)):
            with pytest.raises(AttributeError):
                setattr(view, name, value)
    finally:
        view.release()


def test_host_region_view_rejects_read_only_memory() -> None:
    view = memoryview(bytes(64))
    try:
        with pytest.raises(ValueError, match="writable memory"):
            HostRegionView(view, keepalive=object())
    finally:
        view.release()


def test_retain_until_exit_keeps_the_foreign_owner_alive(monkeypatch) -> None:
    roots = []
    monkeypatch.setattr(host_region, "_UNSAFE_POINTER_OWNERS", roots)
    owner = object()

    host_region.retain_until_exit(owner)

    assert roots == [owner]


@pytest.mark.parametrize(
    "page_bytes,layers",
    [
        (8, (HostStagingLayerLayout(0, 4),)),
        (8, (HostStagingLayerLayout(1, 4), HostStagingLayerLayout(5, 3))),
        (8, (HostStagingLayerLayout(0, 4), HostStagingLayerLayout(3, 5))),
    ],
)
def test_host_staging_layout_rejects_incomplete_or_overlapping_layers(page_bytes, layers) -> None:
    with pytest.raises(ValueError, match="cover|ranges"):
        HostStagingLayout(page_bytes, 2, layers)


def test_host_staging_pages_normalizes_and_validates_indices() -> None:
    owner = object()
    reservation = HostStagingPages(0, [1, 3], owner)
    assert reservation.indices == (1, 3)
    assert reservation != HostStagingPages(0, [1, 3], object())

    with pytest.raises(ValueError, match="sorted and unique"):
        HostStagingPages(1, [3, 1], object())


def test_layer_page_routes_freezes_sequences() -> None:
    device_pages = [1, 2]
    host_pages = [3, 4]
    routes = cache_transfer_module.LayerPageRoutes(device_pages, host_pages)

    device_pages[0] = 9
    host_pages[0] = 9

    assert routes.device_pages == (1, 2)
    assert routes.host_pages == (3, 4)


@pytest.mark.parametrize(
    "device_pages,host_pages,error",
    [
        ([0], [0, 1], "equal lengths"),
        ([True], [0], "device page IDs"),
        ([0], [True], "staging page IDs"),
        ([-1], [0], "device page IDs"),
        ([0], [-1], "staging page IDs"),
    ],
)
def test_layer_page_routes_reject_invalid_indices(device_pages, host_pages, error) -> None:
    with pytest.raises(ValueError, match=error):
        cache_transfer_module.LayerPageRoutes(device_pages, host_pages)


def test_staging_page_allocator_keeps_fixed_capacity_and_rejects_bool_indices() -> None:
    allocator = StagingPageAllocator(2)
    capacity_attribute = "capacity_pages"
    with pytest.raises(AttributeError):
        setattr(allocator, capacity_attribute, 3)
    with pytest.raises(ValueError, match="page"):
        StagingPageAllocator(True)
    with pytest.raises(ValueError, match="integers"):
        allocator.reserve([True])


def test_host_staging_layout_rejects_non_layout_layer() -> None:
    with pytest.raises(TypeError, match="HostStagingLayerLayout"):
        HostStagingLayout(4, 1, (object(),))


def test_host_staging_copy_rejects_partial_completion_state() -> None:
    with pytest.raises(ValueError, match="both a reservation ID and transfer"):
        HostStagingCopy(None, 0, None)


class _FakeCopier:
    def __init__(self, _cache, *, layout) -> None:
        self.shutdown_calls = 0
        self.layout = layout
        self.copy_routes = None

    def copy_out(self, routes, _host_pool):
        self.copy_routes = routes
        return _FakeCopy()

    def copy_in(self, routes, _host_pool):
        self.copy_routes = routes
        return _FakeCopy()

    def shutdown(self) -> None:
        self.shutdown_calls += 1


class _FakeCopy:
    def done(self) -> bool:
        return True

    def wait(self) -> None:
        return None


class _FakeHostBuffer:
    def __init__(self, allocation: bytearray, offset: int, size: int) -> None:
        self._allocation = allocation
        self._offset = offset
        self._size = size

    def access(self) -> memoryview:
        return memoryview(self._allocation)[self._offset : self._offset + self._size]


class _FakeHostBufferPool:
    allocations: list[bytearray] = []
    MAX_BUFFER_BYTES = 64 << 20

    def __init__(self, buffer_bytes, buffer_count) -> None:
        if buffer_bytes > self.MAX_BUFFER_BYTES:
            raise ValueError(f"each host buffer must be at most {self.MAX_BUFFER_BYTES} bytes")
        self.buffer_bytes = buffer_bytes
        self._allocations: list[bytearray] = []
        self._buffers: list[_FakeHostBuffer] = []
        for _ in range(buffer_count):
            allocation = bytearray(buffer_bytes)
            self._allocations.append(allocation)
            self.allocations.append(allocation)
            self._buffers.append(_FakeHostBuffer(allocation, 0, buffer_bytes))

    def __len__(self) -> int:
        return len(self._buffers)

    def buffer(self, index: int) -> _FakeHostBuffer:
        return self._buffers[index]

    def regions(self) -> list[tuple[int, int]]:
        return [
            (ctypes.addressof(ctypes.c_ubyte.from_buffer(allocation)), len(allocation))
            for allocation in self._allocations
        ]


def _fake_engine_cache(
    page_bytes: tuple[int, ...] = (4,),
    groups: tuple[tuple[int, tuple[int, ...]], ...] = ((0, (0,)),),
):
    offset = 0
    layer_ranges = []
    layers_by_group: dict[int, list[int]] = {}
    for logical_group, layers in groups:
        layers_by_group.setdefault(logical_group, []).extend(layers)
    for _logical_group, layers in sorted(layers_by_group.items()):
        group_ranges = []
        for layer in layers:
            group_ranges.append((offset, page_bytes[layer]))
            offset += page_bytes[layer]
        layer_ranges.append(group_ranges)
    layout = SimpleNamespace(buffer_bytes=offset, layer_ranges=layer_ranges)
    engine_groups = [
        SimpleNamespace(pool=layer, layers=(layer,), logical_group=logical_group)
        for logical_group, layers in groups
        for layer in layers
    ]
    return SimpleNamespace(
        blocks=2,
        layers=[bytearray(2 * size) for size in page_bytes],
        layout=lambda: layout,
        spec=SimpleNamespace(
            pools=[SimpleNamespace(bytes=size) for size in page_bytes],
            groups=engine_groups,
        ),
    )


def _patch_bounded_staging_engine(monkeypatch, *, max_buffer_bytes=64 << 20):
    allocations = []
    copiers = []
    _FakeHostBufferPool.allocations = allocations
    monkeypatch.setattr(_FakeHostBufferPool, "MAX_BUFFER_BYTES", max_buffer_bytes)

    def create_copier(cache, *, layout):
        assert layout is cache.layout()
        copier = _FakeCopier(cache, layout=layout)
        copiers.append(copier)
        return copier

    monkeypatch.setattr(cache_transfer_module.engine, "Copier", create_copier, raising=False)
    monkeypatch.setattr(
        cache_transfer_module.engine, "HostBufferPool", _FakeHostBufferPool, raising=False
    )
    return allocations, copiers


def test_host_buffer_pool_owns_allocations_across_cache_rebind(monkeypatch) -> None:
    allocations, copiers = _patch_bounded_staging_engine(monkeypatch)
    first_cache = _fake_engine_cache()
    staging = HostStaging(first_cache, chips=1, capacity_pages=2)
    old_host_pool = staging._host_pool
    regions = staging.regions()

    assert len(allocations) == staging.layout.capacity_pages == 2
    assert len(regions) == staging.layout.capacity_pages
    assert [size for _address, size in regions] == [staging.layout.page_bytes] * 2
    assert old_host_pool.buffer_bytes == staging.layout.page_bytes

    staging.release_engine_cache(first_cache)
    assert staging._host_pool is old_host_pool

    staging.restore_engine_cache(_fake_engine_cache())
    assert staging._host_pool is old_host_pool
    assert staging.regions() == regions
    assert len(allocations) == 2


def test_staging_maps_reserved_pages_across_bounded_allocations(monkeypatch) -> None:
    _allocations, _copiers = _patch_bounded_staging_engine(monkeypatch)
    staging = HostStaging(_fake_engine_cache(), chips=1, capacity_pages=3)
    regions = staging.regions()
    assert [size for _address, size in regions] == [4, 4, 4]

    reservation = staging.reserve_pages([0, 2])
    addresses = staging.begin_transport(reservation)
    assert addresses == (regions[0][0], regions[2][0])

    staging.complete_transport(reservation)
    staging.release(reservation)


def test_staging_rejects_a_page_larger_than_one_dma_allocation(monkeypatch) -> None:
    _allocations, copiers = _patch_bounded_staging_engine(monkeypatch, max_buffer_bytes=8)
    with pytest.raises(ValueError, match="at most 8 bytes"):
        HostStaging(_fake_engine_cache(page_bytes=(9,)), chips=1, capacity_pages=1)
    assert len(copiers) == 1
    assert copiers[0].shutdown_calls == 1


def test_staging_group_shares_copier_and_rejects_teardown_with_active_pool(monkeypatch) -> None:
    _allocations, copiers = _patch_bounded_staging_engine(monkeypatch)
    cache = _fake_engine_cache()
    with pytest.raises(ValueError, match="at least one chip"):
        HostStagingGroup(cache, chips=True)
    with pytest.raises(ValueError, match="at least one chip"):
        HostStagingGroup(cache, chips=1.5)
    group = HostStagingGroup(cache, chips=1)
    first = group.attach(None, capacity_pages=2)
    second = group.attach(None, capacity_pages=1)
    with pytest.raises(ValueError, match="page"):
        group.attach(first, capacity_pages=True)
    with pytest.raises(ValueError, match="page"):
        group.attach(first, capacity_pages=2.0)
    reservation = second.try_acquire(1)
    assert reservation is not None

    assert first._copier is copiers[0]
    assert second._copier is copiers[0]
    with pytest.raises(RuntimeError, match="remain active"):
        group.close()
    assert copiers[0].shutdown_calls == 0
    available = first.try_acquire(1)
    assert available is not None
    first.release(available)

    second.release(reservation)
    group.close()
    assert copiers[0].shutdown_calls == 1
    assert first._cache is None
    assert second._cache is None
    assert group.closed
    assert group.cache is None
    assert group._copier is None
    with pytest.raises(RuntimeError, match="group is closed"):
        group.attach(None, capacity_pages=1)


def test_staging_group_reuses_registered_pools_across_cache_generations(monkeypatch) -> None:
    allocations, copiers = _patch_bounded_staging_engine(monkeypatch)
    first_cache = _fake_engine_cache()
    first_group = HostStagingGroup(first_cache, chips=1)
    first = first_group.attach(None, capacity_pages=2)
    second = first_group.attach(None, capacity_pages=1)
    addresses = (first.regions()[0][0], second.regions()[0][0])
    allocation_count = len(allocations)
    assert allocation_count == 3

    first_group.close()
    next_group = HostStagingGroup(_fake_engine_cache(), chips=1)
    assert next_group.attach(first, capacity_pages=2) is first
    assert next_group.attach(second, capacity_pages=1) is second
    assert first._copier is copiers[1]
    assert second._copier is copiers[1]
    assert len(allocations) == allocation_count
    assert (first.regions()[0][0], second.regions()[0][0]) == addresses

    next_group.close()


@pytest.mark.parametrize("during_network_transfer", [False, True])
def test_bounded_staging_rejects_cache_release_with_active_reservation(
    monkeypatch, during_network_transfer: bool
) -> None:
    _allocations, copiers = _patch_bounded_staging_engine(monkeypatch)
    cache = _fake_engine_cache()
    staging = HostStaging(cache, chips=1, capacity_pages=2)
    reservation = staging.try_acquire(1)
    assert reservation is not None
    if during_network_transfer:
        staging.begin_transport(reservation)

    with pytest.raises(RuntimeError, match="staging pages.*remain active"):
        staging.release_engine_cache(cache)
    assert copiers[0].shutdown_calls == 0

    if during_network_transfer:
        staging.complete_transport(reservation)
    staging.release(reservation)
    staging.release_engine_cache(cache)
    assert staging._copier is None


def test_bounded_staging_waits_for_its_page_reservation_to_release(monkeypatch) -> None:
    _allocations, _copiers = _patch_bounded_staging_engine(monkeypatch)
    cache = _fake_engine_cache()
    staging = HostStaging(cache, chips=1, capacity_pages=1)
    held = staging.try_acquire(1)
    assert held is not None

    waiting = Event()
    try_acquire = staging._page_allocator.try_acquire

    def observe_wait(page_count: int):
        reservation = try_acquire(page_count)
        if reservation is None:
            waiting.set()
        return reservation

    monkeypatch.setattr(staging._page_allocator, "try_acquire", observe_wait)
    with ThreadPoolExecutor(max_workers=1) as executor:
        waiting_acquisition = executor.submit(staging.acquire, 1, timeout=1)
        assert waiting.wait(timeout=1)
        staging.release(held)
        acquired = waiting_acquisition.result(timeout=1)

    assert acquired is not None
    staging.release(acquired)
    staging.release_engine_cache(cache)


def test_staging_uses_engine_logical_group_order_and_routes_whole_groups(monkeypatch) -> None:
    _allocations, copiers = _patch_bounded_staging_engine(monkeypatch)
    cache = _fake_engine_cache(
        page_bytes=(4, 8, 4),
        groups=((9, (0,)), (2, (2,)), (2, (1,))),
    )
    staging = HostStaging(cache, chips=1, capacity_pages=2)

    assert cache_transfer_module.cache_layer_offsets(cache, chips=1) == (12, 4, 0)
    assert cache_transfer_module.cache_staging_page_bytes(cache, chips=1) == 16

    reservation = staging.try_acquire(2)
    assert reservation is not None
    routes = {
        0: cache_transfer_module.LayerPageRoutes([0], [1]),
        1: cache_transfer_module.LayerPageRoutes([1], [0]),
        2: cache_transfer_module.LayerPageRoutes([1], [0]),
    }
    staging.copy_pages(cache, routes, reservation, to_host=True).wait()
    assert copiers[0].copy_routes == [(0, [(0, 1)]), (1, [(1, 0)])]
    staging.release(reservation)
    staging.release_engine_cache(cache)


def test_staging_rejects_partial_logical_group_routes(monkeypatch) -> None:
    _allocations, _copiers = _patch_bounded_staging_engine(monkeypatch)
    cache = _fake_engine_cache(page_bytes=(4, 8), groups=((0, (0, 1)),))
    staging = HostStaging(cache, chips=1, capacity_pages=1)
    reservation = staging.try_acquire(1)
    assert reservation is not None

    with pytest.raises(ValueError, match="complete logical group"):
        staging.copy_pages(
            cache,
            {0: cache_transfer_module.LayerPageRoutes([0], [0])},
            reservation,
            to_host=True,
        )

    staging.release(reservation)
    staging.release_engine_cache(cache)


def test_staging_rejects_bool_layer_key_and_non_boolean_direction(monkeypatch) -> None:
    _allocations, _copiers = _patch_bounded_staging_engine(monkeypatch)
    cache = _fake_engine_cache()
    staging = HostStaging(cache, chips=1, capacity_pages=1)
    reservation = staging.try_acquire(1)
    assert reservation is not None
    routes = cast(
        dict[int, cache_transfer_module.LayerPageRoutes],
        {False: cache_transfer_module.LayerPageRoutes([0], [0])},
    )

    with pytest.raises(ValueError, match="unknown layer"):
        staging.copy_pages(cache, routes, reservation, to_host=True)

    staging.release(reservation)
    staging.release_engine_cache(cache)
