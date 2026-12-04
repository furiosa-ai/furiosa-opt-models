import asyncio
import threading
from types import SimpleNamespace

import pytest


def test_mooncake_staging_capacity_accounts_for_tensor_parallel_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_vllm.cache as cache
    import furiosa_opt_vllm.mooncake_transfer as mooncake

    class _Spec:
        page_size_bytes = 64

    monkeypatch.setattr(cache, "FullAttentionSpec", _Spec)
    spec = _Spec()
    group = SimpleNamespace(layer_names=["layers.0", "layers.1"], kv_cache_spec=spec)
    config = SimpleNamespace(
        transfer_groups=[group],
        kv_cache_groups=[group],
        num_blocks=10,
    )

    assert mooncake._staging_capacity_pages(config, chips=2, budget_bytes=768) == 3


class _Transfer:
    def __init__(self, complete) -> None:
        self._complete = complete

    def wait(self) -> None:
        self._complete()


class _HostStaging:
    def __init__(self, cache, chips: int, capacity_pages: int) -> None:
        layer_bytes = [pool.bytes * chips for pool in cache.spec.pools]
        offsets = []
        offset = 0
        for group in cache.spec.groups:
            for layer in group.layers:
                offsets.append((layer, offset, layer_bytes[group.pool]))
                offset += layer_bytes[group.pool]
        self.device_page_bytes = {
            layer: cache.spec.pools[group.pool].bytes
            for group in cache.spec.groups
            for layer in group.layers
        }
        self.layout = SimpleNamespace(
            page_bytes=offset,
            capacity_pages=capacity_pages,
            layers=tuple(
                SimpleNamespace(byte_offset=byte_offset, page_bytes=page_bytes)
                for _layer, byte_offset, page_bytes in sorted(offsets)
            ),
        )
        self._buffer = bytearray(self.layout.page_bytes * capacity_pages)
        self._available = list(range(capacity_pages))
        self._next_identifier = 0
        self.events: list[tuple[object, ...]] = []

    def host_region_view(self):
        return SimpleNamespace(view=memoryview(self._buffer))

    def try_acquire(self, count: int):
        if len(self._available) < count:
            return None
        indices = tuple(self._available[:count])
        del self._available[:count]
        self._next_identifier += 1
        return SimpleNamespace(indices=indices, identifier=self._next_identifier)

    def copy_pages(self, _cache, pages_by_layer, reservation, *, to_host: bool):
        for page_index, host_page in enumerate(reservation.indices):
            for layer, device_pages in pages_by_layer.items():
                if page_index >= len(device_pages):
                    continue
                layer_layout = self.layout.layers[layer]
                device_page = device_pages[page_index]
                host_offset = host_page * self.layout.page_bytes + layer_layout.byte_offset
                device_offset = device_page * self.device_page_bytes[layer]
                direction = "hbm-to-host" if to_host else "host-to-hbm"
                offsets = (device_offset, host_offset) if to_host else (host_offset, device_offset)
                self.events.append((direction, layer, *offsets))
        return _Transfer(lambda: None)

    def begin_transport(self, _reservation) -> None:
        pass

    def complete_transport(self, _reservation) -> None:
        pass

    def release(self, reservation) -> None:
        self._available.extend(reservation.indices)
        self._available.sort()


class _TensorView:
    def as_strided(self, shape, _strides, *, storage_offset=0):
        result = _TensorView()
        result.shape = shape
        result.storage_offset = storage_offset
        return result

    def view(self, *shape):
        self.shape = shape
        return self


def _runner(chips: int = 2, page_bytes: int = 24):
    blocks = 100_000
    cache = SimpleNamespace(
        blocks=blocks,
        layers=[object(), object()],
        spec=SimpleNamespace(
            groups=[SimpleNamespace(pool=0, layers=[0, 1])],
            pools=[SimpleNamespace(bytes=page_bytes)],
        ),
    )

    class Decoder:
        model = SimpleNamespace(parallel=chips)

    return SimpleNamespace(cache=cache, model=Decoder()), page_bytes, blocks


def _connector(mooncake, staging):
    connector = object.__new__(mooncake.FuriosaMooncakeConnector)
    connector._staging = staging
    connector._send_staging = {}
    connector._active_chunk_sends = {}
    connector._staging_lifecycle_lock = threading.Lock()
    connector._pending_sends = {}
    connector._chunked_transfers = set()
    connector._chunked_requests = {}
    connector._receive_staging = {}
    connector._staging_failed_receives = set()
    connector._uncertain_receives = set()
    connector._uncertain_receives_lock = threading.Lock()
    connector._empty_receives = set()
    connector._receive_pages = None
    connector._receive_reservations = {}
    connector._active_receives = set()
    connector._shutdown_started = False
    connector.connector_worker = None
    return connector


def test_mooncake_uses_bounded_staging_for_selected_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec

    import furiosa_opt_vllm.mooncake_transfer as mooncake

    page_spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
    page_bytes = page_spec.page_size_bytes
    runner, _, blocks = _runner(page_bytes=page_bytes)
    monkeypatch.setattr(mooncake, "HostStaging", _HostStaging)
    monkeypatch.setattr(mooncake, "cache_staging_capacity", lambda *_args: 2)
    monkeypatch.setattr(torch, "frombuffer", lambda *_args, **_kwargs: _TensorView())
    monkeypatch.setattr(mooncake, "Decoder", runner.model.__class__)
    group = KVCacheGroupSpec(layer_names=["layers.0", "layers.1"], kv_cache_spec=page_spec)
    config = SimpleNamespace(
        transfer_group_index_by_layer={"layers.0": 0, "layers.1": 0},
        transfer_groups=[group],
        kv_cache_groups=[group],
        num_blocks=blocks,
    )
    staging = mooncake._CacheStaging(runner, config, budget_bytes=1024 * 1024)
    layout = staging.pool.layout

    assert staging.pool.layout.capacity_pages < blocks
    assert [tuple(layer.view.shape) for layer in staging.layers.values()] == [
        (staging.pool.layout.capacity_pages, page_bytes * 2)
    ] * 2

    send = staging.try_stage([[1, 2]])
    assert send is not None
    staging.begin_send(send)
    assert staging.pool.events == [
        (
            "hbm-to-host",
            layer,
            page * page_bytes,
            layout.layers[layer].byte_offset + stage * layout.page_bytes,
        )
        for page, stage in ((1, 0), (2, 1))
        for layer in range(2)
    ]
    staging.finish_send(send)

    receive = staging.try_receive([[3]])
    assert receive is not None
    assert staging.finish_receive(receive, success=True) is None
    assert staging.pool.events[-2:] == [
        (
            "host-to-hbm",
            layer,
            layout.layers[layer].byte_offset,
            3 * page_bytes,
        )
        for layer in range(2)
    ]


def test_connector_rewrites_native_send_and_receive_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_vllm.mooncake_transfer as mooncake

    send = SimpleNamespace(
        reservation=SimpleNamespace(identifier=1),
        staging_pages_by_group=[[31, 32]],
    )
    receive = SimpleNamespace(
        reservation=SimpleNamespace(identifier=2),
        device_pages_by_group=[[3]],
        staging_pages_by_group=[[41]],
    )

    class _Staging:
        pool = SimpleNamespace(layout=SimpleNamespace(capacity_pages=4))
        receive_calls = []

        def try_stage(self, groups):
            assert groups == [[1, 2]]
            return send

        def begin_send(self, staged):
            assert staged is send

        def try_receive(self, groups):
            self.receive_calls.append(groups)
            assert groups == [[3]]
            return receive

    request = SimpleNamespace(local_block_ids=[[3]])
    metadata = SimpleNamespace(
        reqs_to_send={"send": ("transfer", [[1, 2]])},
        reqs_to_recv={"prefill": {"receive": request}},
    )
    connector = _connector(mooncake, _Staging())
    connector._get_connector_metadata = lambda: metadata
    observed: dict[str, object] = {}

    def start_load(self, _forward_context, **_kwargs):
        observed["sends"] = dict(metadata.reqs_to_send)

    monkeypatch.setattr(mooncake._MooncakeConnector, "start_load_kv", start_load)

    connector.start_load_kv(object())

    async def start_receive(requests_by_engine):
        observed["receive_ids"] = request.local_block_ids

    asyncio.run(
        connector._start_load_kv(
            SimpleNamespace(_handle_failed_recv=lambda *_args: None),
            start_receive,
            metadata.reqs_to_recv,
        )
    )

    assert observed["sends"] == {"send": ("transfer", [[31, 32]])}
    assert observed["receive_ids"] == [[41]]
    assert connector._staging.receive_calls == [[[3]]]
    assert connector._send_staging == {"send": send}
    assert connector._receive_staging == {"receive": receive}


def test_connector_restores_send_metadata_if_staging_setup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_vllm.mooncake_transfer as mooncake

    send = SimpleNamespace(reservation=SimpleNamespace(identifier=1), staging_pages_by_group=[[31]])
    released = []

    class _Staging:
        pool = SimpleNamespace(layout=SimpleNamespace(capacity_pages=4), release=released.append)

        def try_stage(self, _groups):
            return send

        def begin_send(self, _staged):
            raise RuntimeError("staging setup failed")

    metadata = SimpleNamespace(reqs_to_send={"send": ("transfer", [[1]])}, reqs_to_recv={})
    original_sends = dict(metadata.reqs_to_send)
    connector = _connector(mooncake, _Staging())
    connector._get_connector_metadata = lambda: metadata

    def unexpected_start_load(self, *_args, **_kwargs):
        pytest.fail("native Mooncake must not start after staging setup failed")

    monkeypatch.setattr(mooncake._MooncakeConnector, "start_load_kv", unexpected_start_load)

    with pytest.raises(RuntimeError, match="staging setup failed"):
        connector.start_load_kv(object())

    assert metadata.reqs_to_send == original_sends
    assert connector._send_staging == {}
    assert released == [send.reservation]


def test_connector_completes_staging_from_native_transfer_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_vllm.mooncake_transfer as mooncake

    receive_ok = SimpleNamespace(reservation=SimpleNamespace(identifier=1))
    receive_failed = SimpleNamespace(reservation=SimpleNamespace(identifier=2))
    send_done = SimpleNamespace(reservation=SimpleNamespace(identifier=3))
    events = []

    class _Staging:
        def finish_receive(self, staged, *, success):
            events.append(("receive", staged, success))

        def finish_send(self, staged):
            events.append(("send", staged))

    result = SimpleNamespace(
        finished_recving={"ok", "failed"},
        failed_recving={"failed"},
        finished_sending={"sent"},
    )
    connector = _connector(mooncake, _Staging())
    connector._send_staging = {"sent": send_done}
    connector._receive_staging = {"ok": receive_ok, "failed": receive_failed}
    monkeypatch.setattr(
        mooncake._MooncakeConnector,
        "get_transfer_results",
        lambda self, _finished: result,
    )

    returned = connector.get_transfer_results(set())

    assert returned is result
    assert {
        (event[1].reservation.identifier, event[2]) for event in events if event[0] == "receive"
    } == {
        (1, True),
        (2, False),
    }
    assert events[-1] == ("send", send_done)
    assert connector._receive_staging == {}
    assert connector._send_staging == {}


def test_connector_retains_unconfirmed_staging_with_shared_engine_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_vllm.mooncake_transfer as mooncake

    staging = object()
    unresolved = object()
    retained = []
    monkeypatch.setattr(mooncake._MooncakeConnector, "shutdown", lambda self: None)
    monkeypatch.setattr(mooncake, "retain_until_exit", retained.append)
    connector = object.__new__(mooncake.FuriosaMooncakeConnector)
    connector._staging_lifecycle_lock = threading.Lock()
    connector._shutdown_started = False
    connector._receive_reservations = {}
    connector._pending_sends = {}
    connector._staging = staging
    connector._active_chunk_sends = {"chunk": unresolved}
    connector._send_staging = {}
    connector._receive_staging = {}
    connector._empty_receives = set()
    connector._staging_failed_receives = set()

    connector.shutdown()

    assert retained == [(staging, (unresolved,))]
    assert connector._staging is staging


def test_connector_reports_full_receive_pool_as_native_async_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_vllm.mooncake_transfer as mooncake

    full_request = SimpleNamespace(local_block_ids=[[3, 4]])
    staged_request = SimpleNamespace(local_block_ids=[[5, 6]])
    staged_receive = SimpleNamespace(
        reservation=SimpleNamespace(identifier=1),
        device_pages_by_layer={0: [5, 6]},
        staging_pages_by_group=[[20, 21]],
    )
    requests_by_engine = {"prefill": {"full": full_request, "staged": staged_request}}
    observed: dict[str, object] = {}
    failed_requests: list[tuple[dict[str, object], list[str], str]] = []
    result = SimpleNamespace(
        finished_recving={"staged"},
        failed_recving=set(),
        finished_sending=set(),
    )

    class _Staging:
        pool = SimpleNamespace(layout=SimpleNamespace(capacity_pages=4))

        def try_receive(self, blocks):
            if blocks == [[3, 4]]:
                return None
            assert blocks == [[5, 6]]
            return staged_receive

        def finish_receive(self, staged, *, success):
            observed["finished_receive"] = (staged, success)

    connector = _connector(mooncake, _Staging())
    monkeypatch.setattr(mooncake.envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 0)

    def fail_receive(requests, request_ids, reason):
        failed_requests.append((requests, request_ids, reason))

    async def start_load(requests_by_engine):
        observed["reqs_by_engine"] = requests_by_engine
        observed["receive_ids"] = staged_request.local_block_ids

    asyncio.run(
        connector._start_load_kv(
            SimpleNamespace(_handle_failed_recv=fail_receive),
            start_load,
            requests_by_engine,
        )
    )
    assert observed["reqs_by_engine"] == {"prefill": {"staged": staged_request}}
    assert observed["receive_ids"] == [[20, 21]]
    assert failed_requests == [
        (
            {"full": full_request},
            ["full"],
            "Mooncake receive staging exceeded capacity or its wait timeout",
        )
    ]

    monkeypatch.setattr(
        mooncake._MooncakeConnector,
        "get_transfer_results",
        lambda self, _finished: result,
    )
    assert connector.get_transfer_results(set()) is result
    assert result.finished_recving == {"full", "staged"}
    assert result.failed_recving == {"full"}
    assert observed["finished_receive"] == (staged_receive, True)


def test_connector_defers_receive_until_scheduler_staging_is_released(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from furiosa_opt_engine.cache_transfer import StagingPageAllocator
    from furiosa_opt_vllm.mooncake_transfer import FuriosaMooncakeConnector, _MooncakeConnector

    connector = object.__new__(FuriosaMooncakeConnector)
    connector._receive_pages = StagingPageAllocator(capacity_pages=1)
    connector._receive_reservations = {}
    connector._active_receives = set()
    connector._request_pages = lambda _tokens: 1
    monkeypatch.setattr(
        _MooncakeConnector,
        "get_num_new_matched_tokens",
        lambda _self, _request, _computed: (4, True),
    )
    first = SimpleNamespace(request_id="first")
    second = SimpleNamespace(request_id="second")

    assert connector.get_num_new_matched_tokens(first, 0) == (4, True)
    assert connector.get_num_new_matched_tokens(second, 0) == (None, False)

    connector._release_receive(first.request_id)

    assert connector.get_num_new_matched_tokens(second, 0) == (4, True)
    connector._release_receive(second.request_id)


def test_mooncake_reservation_skips_page_list_copies_when_pool_is_full() -> None:
    from furiosa_opt_vllm.mooncake_transfer import _CacheStaging

    class _UncopyablePages:
        def __len__(self) -> int:
            return 1

        def __iter__(self):
            raise AssertionError("a full staging pool must not copy request page lists")

    staging = object.__new__(_CacheStaging)
    staging.group_count = 1
    staging.pool = SimpleNamespace(try_acquire=lambda _count: None)
    staging.layers = {}

    assert staging._try_reserve([_UncopyablePages()]) is None


def test_pending_send_enqueue_failure_preserves_queue_and_releases_staging() -> None:
    import furiosa_opt_vllm.mooncake_transfer as mooncake

    pending = {"send": ("transfer", [[1, 2]])}
    staged = SimpleNamespace(
        reservation=SimpleNamespace(identifier=1),
        staging_pages_by_group=[[31, 32]],
    )
    released = []

    class _Staging:
        pool = SimpleNamespace(layout=SimpleNamespace(capacity_pages=4))

        def try_stage(self, groups):
            assert groups == [[1, 2]]
            return staged

        def begin_send(self, item):
            assert item is staged

        def finish_send(self, item):
            released.append(item)

    def fail_enqueue(_metadata):
        raise RuntimeError("sender event loop is closed")

    connector = _connector(mooncake, _Staging())
    connector._pending_sends = dict(pending)
    connector.connector_worker = SimpleNamespace(start_load_kv=fail_enqueue)

    with pytest.raises(RuntimeError, match="sender event loop is closed"):
        connector._flush_pending_sends(connector._staging)

    assert connector._pending_sends == pending
    assert connector._send_staging == {}
    assert released == [staged]


def test_receive_staging_is_retained_when_native_start_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_vllm.mooncake_transfer as mooncake

    request = SimpleNamespace(local_block_ids=[[3, 4]])
    staged = SimpleNamespace(
        reservation=SimpleNamespace(identifier=1),
        device_pages_by_group=[[3, 4]],
        staging_pages_by_group=[[41, 42]],
    )
    failed_requests: list[tuple[dict[str, object], list[str], str]] = []

    class _Staging:
        pool = SimpleNamespace(layout=SimpleNamespace(capacity_pages=4))

        def try_receive(self, _blocks):
            return staged

    connector = _connector(mooncake, _Staging())

    async def fail_native_start(_requests_by_engine):
        raise RuntimeError("native Mooncake start failed")

    def fail_receive(requests, request_ids, reason):
        failed_requests.append((requests, request_ids, reason))

    asyncio.run(
        connector._start_load_kv(
            SimpleNamespace(_handle_failed_recv=fail_receive),
            fail_native_start,
            {"prefill": {"receive": request}},
        )
    )

    assert request.local_block_ids == [[41, 42]]
    assert failed_requests[0][0]["receive"].local_block_ids == [[3, 4]]
    assert failed_requests[0][1:] == (["receive"], "transfer failed: native Mooncake start failed")
    assert connector._uncertain_receives == {"receive"}
    assert connector._receive_staging == {"receive": staged}


def test_native_submission_failure_rolls_back_send_staging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import furiosa_opt_vllm.mooncake_transfer as mooncake

    send = SimpleNamespace(
        reservation=SimpleNamespace(identifier=1),
        staging_pages_by_group=[[31]],
    )
    receive_request = SimpleNamespace(local_block_ids=[[3]])
    original_sends = {"send": ("transfer", [[1]])}
    metadata = SimpleNamespace(
        reqs_to_send=dict(original_sends),
        reqs_to_recv={"prefill": {"receive": receive_request}},
    )
    finished_sends = []

    class _Staging:
        pool = SimpleNamespace(
            layout=SimpleNamespace(capacity_pages=4), release=lambda _reservation: None
        )

        def try_stage(self, _groups):
            return send

        def begin_send(self, _staged):
            pass

        def finish_send(self, staged):
            finished_sends.append(staged)

    connector = _connector(mooncake, _Staging())
    connector._get_connector_metadata = lambda: metadata
    connector._require_staging = lambda: connector._staging

    def fail_native_start(self, _forward_context, **_kwargs):
        assert metadata.reqs_to_send == {"send": ("transfer", [[31]])}
        assert receive_request.local_block_ids == [[3]]
        raise RuntimeError("native send enqueue failed")

    monkeypatch.setattr(mooncake._MooncakeConnector, "start_load_kv", fail_native_start)

    with pytest.raises(RuntimeError, match="native send enqueue failed"):
        connector.start_load_kv(object())

    assert metadata.reqs_to_send == original_sends
    assert connector._send_staging == {}
    assert finished_sends == [send]
    assert connector._receive_staging == {}
    assert receive_request.local_block_ids == [[3]]
