import threading
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("to_host", [True, False], ids=["gather", "scatter"])
def test_nixl_worker_routes_group_pages_to_engine_layers(
    monkeypatch: pytest.MonkeyPatch, to_host: bool
) -> None:
    import furiosa_opt_vllm.nixl as nixl

    cache = object()
    events = []

    reservation = object()
    staging = SimpleNamespace(layer_buffers=["host-0", "host-1"], chips=2)

    def reserve_slots(slots):
        events.append(("reserve", slots))
        return reservation

    def copy_pages(cache_arg, layers_arg, reservation_arg, *, to_host):
        events.append(("copy", cache_arg, layers_arg, reservation_arg, to_host))
        return SimpleNamespace(wait=lambda: events.append(("wait",)))

    def release(reservation_arg):
        events.append(("release", reservation_arg))

    staging.reserve_slots = reserve_slots
    staging.copy_pages = copy_pages
    staging.release = release

    views = SimpleNamespace(
        runner=object(),
        layers={
            "layers.0": SimpleNamespace(index=0, group=1),
            "layers.1": SimpleNamespace(index=1, group=0),
        },
        staging=staging,
    )
    worker = object.__new__(nixl._BoundedNixlWorker)
    worker._engine_views = views
    worker._reorder_pages = lambda pages, *, to_nixl: events.append(("reorder", pages, to_nixl))
    monkeypatch.setattr(nixl.residency, "cache", lambda _runner: cache)

    logical_pages = ([10, 11], [20])
    staging_pages = ([3, 4], [8])
    worker._copy_pages(logical_pages, staging_pages, to_host=to_host)

    copy_event = next(event for event in events if event[0] == "copy")
    assert copy_event[1] is cache
    assert copy_event[3] is reservation
    assert copy_event[4] is to_host
    assert events[0] == ("reserve", [3, 4, 8])
    assert events[-1] == ("release", reservation)
    routes = copy_event[2]
    assert routes[0].device_pages == [20]
    assert routes[0].host_slots == [8]
    assert routes[1].device_pages == [10, 11]
    assert routes[1].host_slots == [3, 4]
    assert [event[0] for event in events] == (
        ["reserve", "copy", "wait", "reorder", "release"]
        if to_host
        else ["reserve", "reorder", "copy", "wait", "release"]
    )
    reorder_event = next(event for event in events if event[0] == "reorder")
    assert reorder_event[1] == staging_pages
    assert reorder_event[2] is to_host


def test_nixl_page_layout_conversion_round_trips() -> None:
    import torch

    import furiosa_opt_vllm.nixl as nixl

    engine_page = torch.arange(3 * 2 * 2 * 4, dtype=torch.float32).view(3, 2, 2, 4)
    nixl_page = torch.empty((2, 3, 8), dtype=engine_page.dtype)

    nixl._engine_page_to_nixl(engine_page, nixl_page)

    expected = torch.cat(
        (engine_page[:, 0].permute(1, 0, 2), engine_page[:, 1].permute(1, 0, 2)),
        dim=-1,
    )
    assert torch.equal(nixl_page, expected)

    restored = torch.empty_like(engine_page)
    nixl._nixl_page_to_engine(nixl_page, restored)

    assert torch.equal(restored, engine_page)


@pytest.mark.parametrize("slots", [(1, 2, 4), (3, 1, 4)], ids=["contiguous", "fragmented"])
def test_nixl_worker_reorder_round_trips_aliased_staging_pages(slots) -> None:
    import torch

    import furiosa_opt_vllm.nixl as nixl

    capacity = 5
    shape = (3, 2, 2, 4)
    dtype = torch.int32
    page_bytes = 3 * 2 * 2 * 4 * torch.empty((), dtype=dtype).element_size()
    slot_bytes = 2 * page_bytes
    backing = bytearray(capacity * slot_bytes)
    page_major = torch.frombuffer(backing, dtype=torch.uint8)
    original_by_layer = []
    layers = {}
    for layer_index in range(2):
        raw = page_major.as_strided(
            (capacity, page_bytes),
            (slot_bytes, 1),
            storage_offset=layer_index * page_bytes,
        )
        engine_pages = raw.view(dtype).view(capacity, *shape)
        original = (
            torch.arange(capacity * 3 * 2 * 2 * 4, dtype=dtype).view(capacity, *shape)
            + layer_index * 10_000
        )
        engine_pages.copy_(original)
        nixl_pages = raw.view(dtype).view(capacity, 2, 3, 8)
        original_by_layer.append(original)
        layers[f"layers.{layer_index}"] = SimpleNamespace(
            group=0,
            raw=raw,
            nixl=nixl_pages,
            shape=shape,
            dtype=dtype,
            page_bytes=page_bytes,
        )

    worker = object.__new__(nixl._BoundedNixlWorker)
    worker._engine_views = SimpleNamespace(
        capacity_pages=capacity,
        layers=layers,
        _transform_scratch=bytearray(4 * page_bytes),
        _transform_buffer_bytes=2 * page_bytes,
        _transform_batch_pages=2,
        _transform_lock=threading.Lock(),
    )

    expected_by_layer = []
    indices = torch.tensor(slots, dtype=torch.long)
    for layer_index, original in enumerate(original_by_layer):
        nixl_pages = layers[f"layers.{layer_index}"].nixl
        expected = nixl_pages.clone()
        converted = expected.new_empty((len(slots), 2, 3, 8))
        nixl._engine_pages_to_nixl(original[list(slots)], converted)
        expected.index_copy_(0, indices, converted)
        expected_by_layer.append(expected)

    worker._reorder_pages((slots,), to_nixl=True)
    for index, expected in enumerate(expected_by_layer):
        assert torch.equal(layers[f"layers.{index}"].nixl, expected)

    worker._reorder_pages((slots,), to_nixl=False)
    for index, original in enumerate(original_by_layer):
        restored = layers[f"layers.{index}"].raw.view(dtype).view(capacity, *shape)
        assert torch.equal(restored, original)


def test_nixl_staged_request_reuses_unchanged_slots_and_tracks_reordered_pages() -> None:
    import furiosa_opt_vllm.nixl as nixl

    state = nixl._StagedRequest.create(SimpleNamespace(slots=(4, 5)), groups=1, source=True)
    state.add(([7, 8],))
    mapping = state.slots_by_group[0]

    state.add(([7, 8],))
    assert state.slots_by_group[0] is mapping

    state.add(([8, 7],))
    assert state.map(([8, 7],)) == ([5, 4],)
