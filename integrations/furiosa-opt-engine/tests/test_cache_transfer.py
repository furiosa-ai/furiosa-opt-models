from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from typing import cast

import pytest

from furiosa_opt_engine import cache_transfer as cache_transfer_module
from furiosa_opt_engine.cache_transfer import (
    HostStaging,
    HostStagingBinding,
    HostStagingCopy,
    HostStagingLayerLayout,
    HostStagingLayout,
    HostStagingPages,
    StagingSlotAllocator,
)
from furiosa_opt_engine.host_region import HostRegion, HostRegionView



def test_host_region_view_requires_an_allocation_owner() -> None:
    view = memoryview(bytearray(64))
    try:
        with pytest.raises(ValueError, match="require an allocation owner"):
            HostRegionView(view, keepalive=None)
    finally:
        view.release()


@pytest.mark.parametrize("address", [0, -1, True])
def test_host_region_rejects_invalid_address(address: int) -> None:
    with pytest.raises(ValueError, match="address"):
        HostRegion(address, 64)


@pytest.mark.parametrize("size", [0, -1, True])
def test_host_region_rejects_invalid_size(size: int) -> None:
    with pytest.raises(ValueError, match="size"):
        HostRegion(0x1000, size)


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


@pytest.mark.parametrize(
    "slot_bytes,layers",
    [
        (8, (HostStagingLayerLayout(0, 4),)),
        (8, (HostStagingLayerLayout(1, 4), HostStagingLayerLayout(5, 3))),
        (8, (HostStagingLayerLayout(0, 4), HostStagingLayerLayout(3, 5))),
    ],
)
def test_host_staging_layout_rejects_incomplete_or_overlapping_layers(slot_bytes, layers) -> None:
    with pytest.raises(ValueError, match="cover|ranges"):
        HostStagingLayout(slot_bytes, 2, layers)


def test_host_staging_pages_normalizes_and_validates_indices() -> None:
    owner = object()
    reservation = HostStagingPages(0, [1, 3], owner)
    assert reservation.indices == (1, 3)
    assert reservation != HostStagingPages(0, [1, 3], object())

    with pytest.raises(ValueError, match="sorted and unique"):
        HostStagingPages(1, [3, 1], object())


def test_layer_page_routes_freezes_sequences() -> None:
    device_pages = [1, 2]
    host_slots = [3, 4]
    routes = cache_transfer_module.LayerPageRoutes(device_pages, host_slots)

    device_pages[0] = 9
    host_slots[0] = 9

    assert routes.device_pages == (1, 2)
    assert routes.host_slots == (3, 4)


@pytest.mark.parametrize(
    "device_pages,host_slots,error",
    [
        ([0], [0, 1], "equal lengths"),
        ([True], [0], "device page IDs"),
        ([0], [True], "staging slot IDs"),
        ([-1], [0], "device page IDs"),
        ([0], [-1], "staging slot IDs"),
    ],
)
def test_layer_page_routes_reject_invalid_indices(device_pages, host_slots, error) -> None:
    with pytest.raises(ValueError, match=error):
        cache_transfer_module.LayerPageRoutes(device_pages, host_slots)


def test_staging_slot_allocator_keeps_fixed_capacity_and_rejects_bool_indices() -> None:
    allocator = StagingSlotAllocator(2)
    capacity_attribute = "capacity_pages"
    with pytest.raises(AttributeError):
        setattr(allocator, capacity_attribute, 3)
    with pytest.raises(ValueError, match="page slot"):
        StagingSlotAllocator(True)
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


class _FakeHostPool:
    allocations: list[bytearray] = []

    def __init__(self, copier, _slots, buffer) -> None:
        self.copier = copier
        self.layout = copier.layout
        self.buffer = buffer
        self.slot_bytes = copier.layout.slot_bytes

    @classmethod
    def _contiguous(cls, copier, slots):
        buffer = bytearray(slots * copier.layout.slot_bytes)
        cls.allocations.append(buffer)
        return cls(copier, slots, buffer)

    def _buffer(self) -> bytearray:
        return self.buffer

    def _validate_copier_layout(self, copier) -> None:
        assert self.layout.slot_bytes == copier.layout.slot_bytes
        assert self.layout.layer_ranges == copier.layout.layer_ranges

    def access(self, index: int) -> memoryview:
        start = index * self.slot_bytes
        return memoryview(self.buffer)[start : start + self.slot_bytes]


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
    layout = SimpleNamespace(slot_bytes=offset, layer_ranges=layer_ranges)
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


def _patch_bounded_staging_engine(monkeypatch):
    allocations = []
    copiers = []
    _FakeHostPool.allocations = allocations

    def create_copier(cache, *, layout):
        assert layout is cache.layout()
        copier = _FakeCopier(cache, layout=layout)
        copiers.append(copier)
        return copier

    monkeypatch.setattr(cache_transfer_module.engine, "Copier", create_copier, raising=False)
    monkeypatch.setattr(cache_transfer_module.engine, "HostPool", _FakeHostPool, raising=False)
    return allocations, copiers


def test_host_pool_owns_buffer_across_cache_rebind(monkeypatch) -> None:
    allocations, copiers = _patch_bounded_staging_engine(monkeypatch)
    first_cache = _fake_engine_cache()
    staging = HostStaging(first_cache, chips=1, capacity_pages=2)
    old_host_pool = staging._host_pool
    allocation = old_host_pool.buffer
    region = staging.host_region_view()
    address = region.address

    assert len(allocations) == 1
    assert old_host_pool.copier is staging._copier
    assert region.size == staging.layout.capacity_pages * staging.layout.slot_bytes

    try:
        staging.release_engine_cache(first_cache)
        assert staging._host_pool is old_host_pool
        assert old_host_pool.copier is copiers[0]
        assert old_host_pool.buffer is allocation
        assert region.address == address

        staging.restore_engine_cache(_fake_engine_cache())
        assert staging._host_pool is old_host_pool
        assert old_host_pool.buffer is allocation
        assert len(allocations) == 1
        assert region.address == address
    finally:
        region.release()


def test_staging_binding_shares_copier_and_rejects_teardown_with_active_pool(monkeypatch) -> None:
    _allocations, copiers = _patch_bounded_staging_engine(monkeypatch)
    cache = _fake_engine_cache()
    binding = HostStagingBinding(cache, chips=1)
    first = binding.bind(None, capacity_pages=2)
    second = binding.bind(None, capacity_pages=1)
    reservation = second.try_acquire(1)
    assert reservation is not None

    assert first._copier is copiers[0]
    assert second._copier is copiers[0]
    with pytest.raises(RuntimeError, match="remain active"):
        binding.close()
    assert copiers[0].shutdown_calls == 0
    available = first.try_acquire(1)
    assert available is not None
    first.release(available)

    second.release(reservation)
    binding.close()
    assert copiers[0].shutdown_calls == 1
    assert first._cache is None
    assert second._cache is None
    assert binding.closed


def test_staging_binding_reuses_registered_pools_across_cache_generations(monkeypatch) -> None:
    allocations, copiers = _patch_bounded_staging_engine(monkeypatch)
    first_cache = _fake_engine_cache()
    first_binding = HostStagingBinding(first_cache, chips=1)
    first = first_binding.bind(None, capacity_pages=2)
    second = first_binding.bind(None, capacity_pages=1)
    first_region = first.host_region_view()
    second_region = second.host_region_view()
    addresses = (first_region.region.address, second_region.region.address)

    first_binding.close()
    next_binding = HostStagingBinding(_fake_engine_cache(), chips=1)
    assert next_binding.bind(first, capacity_pages=2) is first
    assert next_binding.bind(second, capacity_pages=1) is second
    assert first._copier is copiers[1]
    assert second._copier is copiers[1]
    assert len(allocations) == 2
    assert (first_region.region.address, second_region.region.address) == addresses

    next_binding.close()
    first_region.release()
    second_region.release()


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

    with pytest.raises(RuntimeError, match="staging slots.*remain active"):
        staging.release_engine_cache(cache)
    assert copiers[0].shutdown_calls == 0

    if during_network_transfer:
        staging.complete_transport(reservation)
    staging.release(reservation)
    staging.release_engine_cache(cache)
    assert staging._host_pool.copier is copiers[0]


def test_bounded_staging_waits_for_its_slot_reservation_to_release(monkeypatch) -> None:
    _allocations, _copiers = _patch_bounded_staging_engine(monkeypatch)
    cache = _fake_engine_cache()
    staging = HostStaging(cache, chips=1, capacity_pages=1)
    held = staging.try_acquire(1)
    assert held is not None

    waiting = Event()
    try_acquire = staging._slots.try_acquire

    def observe_wait(page_count: int):
        reservation = try_acquire(page_count)
        if reservation is None:
            waiting.set()
        return reservation

    monkeypatch.setattr(staging._slots, "try_acquire", observe_wait)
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
