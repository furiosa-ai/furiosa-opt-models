import threading
from types import SimpleNamespace

import pytest


def _save_worker(
    monkeypatch: pytest.MonkeyPatch,
    events: list[tuple],
    *,
    request_count: int = 2,
    fail_submit: int | None = None,
    wait_failures: dict[int, BaseException] | None = None,
    release_failures: dict[int, BaseException] | None = None,
):
    import furiosa_opt_vllm.nixl as nixl

    cache = object()
    reservations = {}
    wait_failures = wait_failures or {}
    release_failures = release_failures or {}

    def reservation_id(reservation):
        return reservations[id(reservation)]

    def reserve_slots(slots):
        index = len(reservations)
        reservation = object()
        reservations[id(reservation)] = index
        events.append(("reserve", index, slots))
        return reservation

    def copy_pages(cache_arg, layers_arg, reservation, *, to_host):
        index = sum(event[0] == "copy" for event in events)
        events.append(("copy", index, reservation_id(reservation), to_host))
        if index == fail_submit:
            raise submission_error

        def wait():
            events.append(("wait", index, reservation_id(reservation)))
            if index in wait_failures:
                raise wait_failures[index]

        return SimpleNamespace(wait=wait)

    def release(reservation):
        index = reservation_id(reservation)
        events.append(("release", index))
        if index in release_failures:
            raise release_failures[index]

    submission_error = RuntimeError("copy submission failed")
    staging = SimpleNamespace(
        reserve_slots=reserve_slots,
        copy_pages=copy_pages,
        release=release,
    )
    worker = object.__new__(nixl._BoundedNixlWorker)
    worker._engine_views = SimpleNamespace(
        runner=object(),
        layers={"layer": SimpleNamespace(index=0, group=0)},
        staging=staging,
    )
    worker._reorder_pages = lambda pages, *, to_nixl: events.append(("reorder", pages, to_nixl))
    monkeypatch.setattr(nixl.residency, "cache", lambda _runner: cache)

    requests = {
        f"request-{index}": SimpleNamespace(local_block_ids=([index + 10],))
        for index in range(request_count)
    }
    metadata = SimpleNamespace(
        staging_slots_by_request={
            request_id: ({index + 10: index},) for index, request_id in enumerate(requests)
        },
        reqs_to_save=requests,
    )
    return worker, metadata, submission_error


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
    assert routes[0].device_pages == (20,)
    assert routes[0].host_slots == (8,)
    assert routes[1].device_pages == (10, 11)
    assert routes[1].host_slots == (3, 4)
    assert [event[0] for event in events] == (
        ["reserve", "copy", "wait", "reorder", "release"]
        if to_host
        else ["reserve", "reorder", "copy", "wait", "release"]
    )
    reorder_event = next(event for event in events if event[0] == "reorder")
    assert reorder_event[1] == staging_pages
    assert reorder_event[2] is to_host


def test_nixl_save_submits_all_copies_before_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    events = []
    worker, metadata, _ = _save_worker(monkeypatch, events)

    worker.save_kv_to_host(metadata)

    copy_indices = [index for index, event in enumerate(events) if event[0] == "copy"]
    first_wait = next(index for index, event in enumerate(events) if event[0] == "wait")
    assert max(copy_indices) < first_wait
    assert [event[:3] for event in events if event[0] == "copy"] == [
        ("copy", 0, 0),
        ("copy", 1, 1),
    ]
    assert [event[1] for event in events if event[0] == "wait"] == [0, 1]
    assert [event[1] for event in events if event[0] == "reorder"] == [([0],), ([1],)]
    assert [event[1] for event in events if event[0] == "release"] == [0, 1]


def test_nixl_save_drains_before_submitting_a_copy_with_shared_device_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    worker, metadata, _ = _save_worker(monkeypatch, events)
    metadata.reqs_to_save["request-1"].local_block_ids = ([10],)
    metadata.staging_slots_by_request["request-1"] = ({10: 1},)

    worker.save_kv_to_host(metadata)

    first_drain = events.index(("wait", 0, 0))
    second_copy = events.index(("copy", 1, 1, True))
    first_reorder = events.index(("reorder", ([0],), True))
    first_release = events.index(("release", 0))
    assert first_drain < first_reorder < first_release < second_copy
    assert [event[1] for event in events if event[0] == "wait"] == [0, 1]
    assert [event[1] for event in events if event[0] == "release"] == [0, 1]


def test_nixl_save_drains_and_releases_when_a_later_submission_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    worker, metadata, submission_error = _save_worker(
        monkeypatch, events, request_count=3, fail_submit=1
    )

    with pytest.raises(RuntimeError, match="copy submission failed") as raised:
        worker.save_kv_to_host(metadata)

    assert raised.value is submission_error
    assert [event[1] for event in events if event[0] == "wait"] == [0]
    assert [event[1] for event in events if event[0] == "release"] == [1, 0]
    assert events.index(("wait", 0, 0)) < events.index(("release", 0))
    assert not any(event[0] == "copy" and event[1] == 2 for event in events)


def test_nixl_save_drains_remaining_copies_and_releases_after_wait_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    wait_error = RuntimeError("copy completion failed")
    release_error = RuntimeError("reservation release failed")
    worker, metadata, _ = _save_worker(
        monkeypatch,
        events,
        wait_failures={0: wait_error},
        release_failures={0: release_error},
    )

    with pytest.raises(RuntimeError, match="copy completion failed") as raised:
        worker.save_kv_to_host(metadata)

    assert raised.value is wait_error
    assert [event[1] for event in events if event[0] == "wait"] == [0, 1]
    assert [event[1] for event in events if event[0] == "release"] == [0, 1]
    assert not any(event[0] == "reorder" and event[1] == ([0],) for event in events)
    assert any(event[0] == "reorder" and event[1] == ([1],) for event in events)
    assert any("reservation release failed" in note for note in raised.value.__notes__)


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

    state = nixl._StagedRequest.create(SimpleNamespace(indices=(4, 5)), groups=1, source=True)
    state.add(([7, 8],))
    mapping = state.slots_by_group[0]

    state.add(([7, 8],))
    assert state.slots_by_group[0] is mapping

    state.add(([8, 7],))
    assert state.map(([8, 7],)) == ([5, 4],)
