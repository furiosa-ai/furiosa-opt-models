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

    def reserve_pages(pages):
        index = len(reservations)
        reservation = object()
        reservations[id(reservation)] = index
        events.append(("reserve", index, pages))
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
        reserve_pages=reserve_pages,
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
        staging_pages_by_request={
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

    def reserve_pages(pages):
        events.append(("reserve", pages))
        return reservation

    def copy_pages(cache_arg, layers_arg, reservation_arg, *, to_host):
        events.append(("copy", cache_arg, layers_arg, reservation_arg, to_host))
        return SimpleNamespace(wait=lambda: events.append(("wait",)))

    def release(reservation_arg):
        events.append(("release", reservation_arg))

    staging.reserve_pages = reserve_pages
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
    assert next(event for event in events if event[0] == "reserve") == (
        "reserve",
        [3, 4, 8],
    )
    assert events[-1] == ("release", reservation)
    routes = copy_event[2]
    assert routes[0].device_pages == (20,)
    assert routes[0].host_pages == (8,)
    assert routes[1].device_pages == (10, 11)
    assert routes[1].host_pages == (3, 4)
    assert [event[0] for event in events] == (
        ["reserve", "copy", "wait", "reorder", "release"]
        if to_host
        else ["reorder", "reserve", "copy", "wait", "release"]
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
    metadata.staging_pages_by_request["request-1"] = ({10: 1},)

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


@pytest.mark.parametrize("pages", [(1, 2, 4), (3, 1, 4)], ids=["contiguous", "fragmented"])
def test_nixl_worker_reorder_round_trips_segmented_staging_pages(pages) -> None:
    import ctypes

    import torch

    import furiosa_opt_vllm.nixl as nixl

    capacity = 5
    shape = (3, 2, 2, 4)
    dtype = torch.int32
    layer_page_bytes = 3 * 2 * 2 * 4 * torch.empty((), dtype=dtype).element_size()
    staging_page_bytes = 2 * layer_page_bytes
    first_backing = bytearray(3 * staging_page_bytes)
    second_backing = bytearray(2 * staging_page_bytes)
    segments = nixl._tensor_segments(
        (
            (ctypes.addressof(ctypes.c_ubyte.from_buffer(first_backing)), len(first_backing)),
            (ctypes.addressof(ctypes.c_ubyte.from_buffer(second_backing)), len(second_backing)),
        ),
        staging_page_bytes,
    )
    views = nixl.EngineCacheViews.__new__(nixl.EngineCacheViews)
    views.capacity_pages = capacity
    views.segments = segments
    views._segment_starts = tuple(segment.first_page for segment in segments)
    original_by_layer = []
    layers = {}
    for layer_index in range(2):
        original = (
            torch.arange(capacity * 3 * 2 * 2 * 4, dtype=dtype).view(capacity, *shape)
            + layer_index * 10_000
        )
        layer_segments = []
        for segment in segments:
            raw = segment.page_major.as_strided(
                (segment.page_count, layer_page_bytes),
                (staging_page_bytes, 1),
                storage_offset=layer_index * layer_page_bytes,
            )
            engine_pages = raw.view(dtype).view(segment.page_count, *shape)
            engine_pages.copy_(
                original[segment.first_page : segment.first_page + segment.page_count]
            )
            nixl_pages = raw.view(dtype).view(segment.page_count, 2, 3, 8)
            layer_segments.append(
                nixl._LayerSegment(segment.first_page, segment.page_count, raw, nixl_pages)
            )
        original_by_layer.append(original)
        layers[f"layers.{layer_index}"] = SimpleNamespace(
            group=0,
            segments=tuple(layer_segments),
            shape=shape,
            dtype=dtype,
            page_bytes=layer_page_bytes,
        )

    worker = object.__new__(nixl._BoundedNixlWorker)
    views.layers = layers
    views._transform_scratch = bytearray(4 * layer_page_bytes)
    views._transform_buffer_bytes = 2 * layer_page_bytes
    views._transform_batch_pages = 2
    views._transform_lock = threading.Lock()
    worker._engine_views = SimpleNamespace(
        capacity_pages=views.capacity_pages,
        layers=views.layers,
        segments=views.segments,
        _segment_starts=views._segment_starts,
        segment_for_page=views.segment_for_page,
        _transform_scratch=views._transform_scratch,
        _transform_buffer_bytes=views._transform_buffer_bytes,
        _transform_batch_pages=views._transform_batch_pages,
        _transform_lock=views._transform_lock,
    )

    expected_by_layer = []
    indices = torch.tensor(pages, dtype=torch.long)
    for layer_index, original in enumerate(original_by_layer):
        nixl_pages = torch.cat(
            [segment.nixl for segment in layers[f"layers.{layer_index}"].segments], dim=0
        )
        expected = nixl_pages.clone()
        converted = expected.new_empty((len(pages), 2, 3, 8))
        nixl._engine_pages_to_nixl(original[list(pages)], converted)
        expected.index_copy_(0, indices, converted)
        expected_by_layer.append(expected)

    worker._reorder_pages((pages,), to_nixl=True)
    for index, expected in enumerate(expected_by_layer):
        actual = torch.cat([segment.nixl for segment in layers[f"layers.{index}"].segments], dim=0)
        assert torch.equal(actual, expected)

    worker._reorder_pages((pages,), to_nixl=False)
    for index, original in enumerate(original_by_layer):
        restored = torch.cat(
            [
                segment.raw.view(dtype).view(segment.page_count, *shape)
                for segment in layers[f"layers.{index}"].segments
            ],
            dim=0,
        )
        assert torch.equal(restored, original)


def test_nixl_descriptor_ids_map_remote_pages_across_segments() -> None:
    import furiosa_opt_vllm.nixl as nixl

    worker = object.__new__(nixl._BoundedNixlWorker)
    worker._engine_views = SimpleNamespace(
        # Local process has one segment; remote process has two per layer.
        segments=(object(),),
        layers={
            "layers.0": SimpleNamespace(index=0, group=0),
            "layers.1": SimpleNamespace(index=1, group=0),
        },
    )
    worker._has_mamba = False
    worker.region_names = ["layers.0", "layers.1"]
    worker.region_group_ids = [0, 0]

    descriptor_ids = worker._compute_desc_ids(
        block_ids=([0, 1, 2],),
        dst_num_blocks=3,
        block_size_ratio=None,
        physical_blocks_per_logical=1,
        region_num_blocks=[2, 1, 2, 1],
        region_group_ids=[0, 0, 0, 0],
    )

    assert descriptor_ids.tolist() == [0, 1, 2, 3, 4, 5]


def test_nixl_descriptor_ids_accept_region_local_page_ids() -> None:
    import furiosa_opt_vllm.nixl as nixl

    worker = object.__new__(nixl._BoundedNixlWorker)
    worker._engine_views = SimpleNamespace(
        segments=(object(),),
        layers={
            "layers.0": SimpleNamespace(index=0, group=0),
            "layers.1": SimpleNamespace(index=1, group=1),
        },
    )
    worker._has_mamba = False
    worker.region_names = ["layers.0", "layers.1"]
    worker.region_group_ids = [0, 1]

    descriptor_ids = worker._compute_desc_ids(
        block_ids=([1], [0], [1], [0]),
        dst_num_blocks=3,
        block_size_ratio=None,
        physical_blocks_per_logical=1,
        region_num_blocks=[2, 1, 2, 1],
        region_group_ids=[0, 1, 2, 3],
    )

    assert descriptor_ids.tolist() == [1, 2, 4, 5]


def test_nixl_staged_request_reuses_unchanged_pages_and_tracks_reordered_pages() -> None:
    import furiosa_opt_vllm.nixl as nixl

    state = nixl._StagedRequest.create(SimpleNamespace(indices=(4, 5)), groups=1, source=True)
    state.add(([7, 8],))
    mapping = state.pages_by_group[0]

    state.add(([7, 8],))
    assert state.pages_by_group[0] is mapping

    state.add(([8, 7],))
    assert state.map(([8, 7],)) == ([5, 4],)
