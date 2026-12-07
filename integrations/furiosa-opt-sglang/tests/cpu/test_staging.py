from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from furiosa_opt_engine.cache_transfer import LayerPageRoutes


def test_staging_buffer_registers_its_allocation_once_across_cache_rebind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from furiosa_opt_sglang import staging

    monkeypatch.setattr(staging, "cache_staging_page_bytes", lambda _cache, _chips: 16)
    cache = object()
    registered: list[tuple[int, int]] = []
    regions = ((0x1000, 16), (0x2000, 16))
    pool = SimpleNamespace(
        layout=SimpleNamespace(capacity_pages=2, page_bytes=16),
        regions=lambda: regions,
    )
    attachments: list[tuple[object, int]] = []

    def attach(existing: Any, capacity_pages: int) -> Any:
        attachments.append((existing, capacity_pages))
        return pool

    buffer = staging.StagingBuffer(32, lambda address, size: registered.append((address, size)))
    group = SimpleNamespace(attach=attach)

    assert buffer.size_bytes == 32
    size_attribute = "size_bytes"
    with pytest.raises(AttributeError):
        setattr(buffer, size_attribute, 64)
    with pytest.raises(RuntimeError, match="not attached"):
        buffer.get_ptr()
    assert buffer.attach_cache(cache, chips=1, group=group) is pool
    assert buffer.get_ptr() == regions[0][0]
    assert buffer.get_size() == 32
    payload = buffer.segment_metadata()
    assert payload is not None
    segments = staging.StagingSegments.decode(payload, base_ptr=regions[0][0], total_bytes=32)
    assert segments.regions == regions
    assert buffer.attach_cache(cache, chips=1, group=group) is pool
    assert attachments == [(None, 2), (pool, 2)]
    assert registered == list(regions)


def test_staging_segments_map_page_offsets_across_allocations() -> None:
    from furiosa_opt_sglang.staging import StagingSegments

    first_segment_bytes = (64 << 20) + 16
    segments = StagingSegments(((0x1000, first_segment_bytes), (0x8000000, 32)))
    decoded = StagingSegments.decode(
        segments.encode(), base_ptr=0x1000, total_bytes=first_segment_bytes + 32
    )

    assert decoded.page_addresses(offset=64 << 20, page_count=2, page_bytes=16) == (
        0x4001000,
        0x8000000,
    )


@pytest.mark.parametrize(
    ("regions", "message"),
    [
        (((0x1000, 32), (0x1010, 48)), "must not overlap"),
        (((1 << 64, 1),), "valid address ranges"),
    ],
)
def test_staging_segments_reject_invalid_ranges(
    regions: tuple[tuple[int, int], ...], message: str
) -> None:
    from furiosa_opt_sglang.staging import StagingSegments

    with pytest.raises(ValueError, match=message):
        StagingSegments(regions)


def test_staging_segments_reject_page_ranges_past_registered_capacity() -> None:
    from furiosa_opt_sglang.staging import StagingSegments

    segments = StagingSegments(((0x1000, 32), (0x8000, 16)))
    with pytest.raises(ValueError, match="exceeds the registered segment map"):
        segments.page_addresses(offset=32, page_count=2, page_bytes=16)


def test_staging_buffer_retries_only_unregistered_regions_after_partial_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from furiosa_opt_sglang import staging

    monkeypatch.setattr(staging, "cache_staging_page_bytes", lambda _cache, _chips: 16)
    regions = ((0x1000, 16), (0x2000, 16))
    pool = SimpleNamespace(
        layout=SimpleNamespace(capacity_pages=2, page_bytes=16),
        regions=lambda: regions,
    )
    registered: list[tuple[int, int]] = []
    attempted: list[int] = []
    fail_once = True

    def register(address: int, size: int) -> None:
        nonlocal fail_once
        attempted.append(address)
        if address == 0x2000 and fail_once:
            fail_once = False
            raise RuntimeError("temporary registration failure")
        registered.append((address, size))

    buffer = staging.StagingBuffer(32, register)
    group = SimpleNamespace(attach=lambda _existing, _capacity_pages: pool)

    with pytest.raises(RuntimeError, match="temporary registration failure"):
        buffer.attach_cache(object(), chips=1, group=group)

    assert registered == [(0x1000, 16)]
    assert buffer.attach_cache(object(), chips=1, group=group) is pool
    assert attempted == [0x1000, 0x2000, 0x2000]
    assert registered == list(regions)


@pytest.mark.parametrize(
    ("payload", "base_ptr", "total_bytes", "message"),
    [
        (b"short", 0x1000, 80, "truncated"),
        (b"FURSG001" + b"\x00\x00\x00\x01" + b"\x00" * 16, 0x1000, 80, "invalid"),
        (None, 0x3000, 80, "published base"),
        (None, 0x1000, 81, "published base"),
    ],
)
def test_staging_segments_reject_invalid_protocol_metadata(
    payload: bytes | None, base_ptr: int, total_bytes: int, message: str
) -> None:
    from furiosa_opt_sglang.staging import StagingSegments

    payload = payload or StagingSegments(((0x1000, 32), (0x8000, 48))).encode()
    with pytest.raises(ValueError, match=message):
        StagingSegments.decode(payload, base_ptr=base_ptr, total_bytes=total_bytes)


def test_staging_segments_reject_page_split_by_allocation_boundary() -> None:
    from furiosa_opt_sglang.staging import StagingSegments

    segments = StagingSegments(((0x1000, 24), (0x8000, 40)))
    with pytest.raises(ValueError, match="splits a cache page"):
        segments.page_addresses(offset=16, page_count=1, page_bytes=16)


def test_staging_registration_appends_metadata_only_to_peer_registration() -> None:
    from furiosa_opt_sglang.staging import _StagingRegistrationSocket

    class Socket:
        def __init__(self) -> None:
            self.messages = []

        def send_multipart(self, message, *args, **kwargs):
            self.messages.append((message, args, kwargs))

    socket = Socket()
    staging_buffer = SimpleNamespace(segment_metadata=lambda: b"segment metadata")
    adapter = _StagingRegistrationSocket(socket, staging_buffer, frame_count=4, room_frame_index=1)

    adapter.send_multipart([b"guard", b"None", b"peer", b"metadata"])
    adapter.send_multipart([b"guard", b"12", b"peer", b"request"])

    assert socket.messages == [
        ([b"guard", b"None", b"peer", b"metadata", b"segment metadata"], (), {}),
        ([b"guard", b"12", b"peer", b"request"], (), {}),
    ]


def test_staging_registration_parser_attaches_the_segment_map() -> None:
    from furiosa_opt_sglang.staging import StagingSegments, parse_staging_registration

    segments = StagingSegments(((0x1000, 32), (0x8000, 48)))

    def parse(_cls, _message):
        return SimpleNamespace(staging_base_ptr=0x1000, staging_total_size=80)

    registration = parse_staging_registration(
        parse,
        object,
        [b"field0", b"field1", segments.encode()],
        segment_frame_index=2,
    )

    assert registration._furiosa_staging_segments == segments


@pytest.mark.parametrize(
    ("frame_count", "room_frame", "parser_frame", "strip_guard"),
    [
        (24, 1, 23, True),
        (20, 0, 20, False),
    ],
)
def test_staging_segment_frame_matches_pinned_framework_registration_layout(
    frame_count: int,
    room_frame: int,
    parser_frame: int,
    strip_guard: bool,
) -> None:
    from furiosa_opt_sglang.staging import (
        StagingSegments,
        _StagingRegistrationSocket,
        parse_staging_registration,
    )

    segments = StagingSegments(((0x1000, 32), (0x8000, 48)))
    frame = segments.encode()
    message = [b"field"] * frame_count
    message[room_frame] = b"None"

    class Socket:
        sent = None

        def send_multipart(self, parts, *_args, **_kwargs):
            self.sent = parts

    socket = Socket()
    adapter = _StagingRegistrationSocket(
        socket,
        SimpleNamespace(segment_metadata=lambda: frame),
        frame_count=frame_count,
        room_frame_index=room_frame,
    )
    adapter.send_multipart(message)
    parsed_message = socket.sent[1:] if strip_guard else socket.sent

    def parse(_cls, _message):
        return SimpleNamespace(staging_base_ptr=0x1000, staging_total_size=80)

    registration = parse_staging_registration(
        parse, object, parsed_message, segment_frame_index=parser_frame
    )

    assert registration._furiosa_staging_segments == segments


def test_staging_page_addresses_preserve_native_contiguous_destinations() -> None:
    from furiosa_opt_sglang.staging import staging_page_addresses

    assert staging_page_addresses(None, 0x1000, 32, 2, 16) == (0x1000, 0x1010)


@pytest.mark.parametrize("size_bytes", [True, 1.5, 0, -1])
def test_staging_buffer_rejects_invalid_size(size_bytes: Any) -> None:
    from furiosa_opt_sglang import staging

    with pytest.raises(ValueError, match="must contain bytes"):
        staging.StagingBuffer(size_bytes, lambda _address, _size: None)


@pytest.mark.parametrize(
    ("chunk_size", "page_size"),
    [(True, 16), (1.5, 16), (-1, 16), (16, True), (16, 1.5), (16, 0)],
)
def test_staging_chunk_pages_rejects_non_integer_or_nonpositive_geometry(
    chunk_size: Any, page_size: Any
) -> None:
    from furiosa_opt_sglang.staging import staging_chunk_pages

    with pytest.raises(ValueError):
        staging_chunk_pages(chunk_size, page_size, "test")


@pytest.mark.parametrize(
    ("size_bytes", "page_bytes"),
    [(True, 16), (256.0, 16), (256, True), (256, 1.5), (256, 0)],
)
def test_decode_staging_allocator_rejects_invalid_geometry(
    size_bytes: Any, page_bytes: Any
) -> None:
    from furiosa_opt_sglang.staging import init_decode_staging_allocator

    with pytest.raises(ValueError):
        init_decode_staging_allocator(lambda _address, _size: None, size_bytes, page_bytes)


def test_sglang_packed_staging_builds_one_engine_route_per_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from furiosa_opt_sglang import staging

    cache = SimpleNamespace()
    pool = SimpleNamespace(layout=SimpleNamespace(layers=(object(), object())))
    captured: dict[str, object] = {}
    released = []
    reservation = object()
    result = SimpleNamespace(done=lambda: True, wait=lambda: None)

    def reserve_pages(pages):
        captured["pages"] = pages
        return reservation

    def submit(cache_arg, routes, reservation_arg, *, to_host):
        captured.update(
            cache=cache_arg, routes=routes, reservation=reservation_arg, to_host=to_host
        )
        return result

    pool.reserve_pages = reserve_pages
    pool.copy_pages = submit
    pool.release = released.append

    handler = SimpleNamespace(
        _transfer_lock=threading.Lock(),
        _transfer_batches=set(),
        kv_manager=SimpleNamespace(),
    )
    decode_req = SimpleNamespace(_staging_failed=False)
    actual = staging.submit_packed_cache_pages(
        handler, decode_req, pool, cache, [7, 9], [3, 4], to_host=False
    )

    assert captured["pages"] == [3, 4]
    assert captured["cache"] is cache
    assert captured["reservation"] is reservation
    assert captured["to_host"] is False
    assert captured["routes"] == {
        0: LayerPageRoutes([7, 9], [3, 4]),
        1: LayerPageRoutes([7, 9], [3, 4]),
    }
    actual.synchronize()
    assert released == [reservation]


def test_scatter_region_maps_suffix_pages_past_protected_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from furiosa_opt_sglang import staging

    storage = object()
    cache = SimpleNamespace(
        storage=storage,
        page_size=2,
        pages=SimpleNamespace(pool=SimpleNamespace(bytes=16), chips=2),
    )
    pool = SimpleNamespace(layout=SimpleNamespace(page_bytes=32, capacity_pages=8))
    staging_buffer = SimpleNamespace(
        buffer=SimpleNamespace(attach_cache=lambda cache_arg, chips, copier: pool)
    )
    handler = object.__new__(staging.EngineDecodeStagingHandler)
    handler.kv_manager = SimpleNamespace(
        engine_cache=cache,
        _staging_group=SimpleNamespace(copier=object()),
    )
    handler.scheduler = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(req_to_token=torch.tensor([[0] * 8, list(range(10, 18))]))
    )
    handler.staging_allocator = SimpleNamespace(buffer=staging_buffer.buffer)
    decode_req = SimpleNamespace(
        req=SimpleNamespace(kv=SimpleNamespace(req_pool_idx=1, cache_protected_len=2))
    )
    calls: list[tuple[object, ...]] = []
    result = object()

    def submit(handler_arg, decode_req_arg, pool_arg, cache_arg, page_ids, host_pages, *, to_host):
        calls.append(
            (handler_arg, decode_req_arg, pool_arg, cache_arg, page_ids, host_pages, to_host)
        )
        return result

    monkeypatch.setattr(staging, "submit_packed_cache_pages", submit)

    actual = handler._scatter_region(96, 1, 2, decode_req)

    assert actual is result
    assert calls == [(handler, decode_req, pool, cache, [7, 8], (3, 4), False)]


@pytest.mark.parametrize(
    ("page_start", "num_pages", "message"),
    [(-1, 1, "page start"), (0, 0, "must contain pages"), (0, -1, "must contain pages")],
)
def test_scatter_region_rejects_invalid_page_ranges(
    page_start: int, num_pages: int, message: str
) -> None:
    from furiosa_opt_sglang.staging import EngineDecodeStagingHandler

    handler = object.__new__(EngineDecodeStagingHandler)

    with pytest.raises(ValueError, match=message):
        handler._scatter_region(0, page_start, num_pages, object())


def test_scatter_rejects_negative_chunk_index() -> None:
    from furiosa_opt_sglang.staging import EngineDecodeStagingHandler

    handler = object.__new__(EngineDecodeStagingHandler)
    handler._transfer_lock = threading.Lock()
    handler._room_to_decode_req = {7: SimpleNamespace(_staging_failed=False)}
    handler._room_to_receiver = {7: SimpleNamespace(chunk_staging_infos=[(1, 0, 0, 0, 1)])}

    assert handler.submit_chunk_scatter(7, -1, 0, 1) is False


def test_scatter_dma_failure_marks_only_the_room_failed() -> None:
    from sglang.srt.disaggregation.base import KVPoll

    from furiosa_opt_sglang import staging

    failure = RuntimeError("engine DMA failed")

    class _FailedCopy:
        def done(self) -> bool:
            return True

        def wait(self) -> None:
            raise failure

    events: list[tuple[object, ...]] = []
    decode_req = SimpleNamespace(
        _staging_failed=False,
        _chunk_events=[],
        req=SimpleNamespace(bootstrap_room=7),
    )
    handler = object.__new__(staging.EngineDecodeStagingHandler)
    handler._transfer_lock = threading.Lock()
    handler._room_to_decode_req = {7: decode_req}
    handler._room_to_receiver = {7: SimpleNamespace(chunk_staging_infos=[(3, 0, 0, 0, 1)])}
    handler._transfer_batches = set()
    handler._transfer_lock = threading.Lock()
    handler.kv_manager = SimpleNamespace(
        record_failure=lambda room, error: events.append(("failure", room, error)),
        update_status=lambda room, status: events.append(("status", room, status)),
    )
    reservation = object()
    host_staging = SimpleNamespace(release=lambda released: events.append(("release", released)))
    batch = staging._TransferBatch(
        handler,
        decode_req,
        host_staging,
        reservation,
        _FailedCopy(),
    )
    handler._scatter_region = lambda *_args: batch

    assert handler.submit_chunk_scatter(7, 0, 0, 1) is True
    batch, alloc_id = decode_req._chunk_events[0]
    assert alloc_id == 3
    assert batch.query() is True
    assert decode_req._staging_failed is True
    assert events[0] == ("release", reservation)
    assert events == [
        ("release", reservation),
        ("failure", 7, str(failure)),
        ("status", 7, KVPoll.Failed),
    ]
