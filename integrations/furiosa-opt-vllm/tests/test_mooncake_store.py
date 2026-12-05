from __future__ import annotations

import threading
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

import furiosa_opt_engine.mooncake as mooncake_module
from furiosa_opt_engine.mooncake import MooncakeIOGuard, UnconfirmedMooncakeIO
from furiosa_opt_vllm.mooncake_store import (
    FuriosaMooncakeStoreConnector,
    FuriosaMooncakeStoreWorker,
    _load_batches,
    _namespace_cache_prefix,
    _oversized_disk_groups,
    _PageOperation,
    _staging_batch_limits,
)
from furiosa_opt_vllm.offload import spec as offload_spec


@pytest.mark.parametrize(
    ("groups", "page_bytes", "disk_budget", "expected"),
    [
        ([], [4096], None, frozenset()),
        (
            [SimpleNamespace(layer_names=("layers.0", "layers.1"))],
            [4096, 4096],
            200_000,
            frozenset(),
        ),
        (
            [
                SimpleNamespace(layer_names=("layers.0",)),
                SimpleNamespace(layer_names=("layers.1",)),
            ],
            [65_536, 4096],
            65_536,
            frozenset({0}),
        ),
    ],
    ids=["no-mooncake-disk", "fits-raw-budget", "reject-single-oversized-key"],
)
def test_oversized_disk_groups_obey_upstream_key_budget(
    groups, page_bytes, disk_budget, expected
) -> None:
    assert _oversized_disk_groups(groups, page_bytes, disk_budget) == expected


def test_load_batches_use_upstream_disk_splitter_and_keep_slot_routes() -> None:
    keys = ["small", "large"]
    addresses = [[0x1000], [0x2000]]
    sizes = [[4096], [8192]]

    batches, oversized_key = _load_batches(keys, addresses, sizes, 20_000)

    assert oversized_key is None
    assert [(batch[0], batch[3]) for batch in batches] == [(["small"], [0]), (["large"], [1])]


def test_load_batches_reject_a_single_key_over_raw_disk_budget() -> None:
    batches, oversized_key = _load_batches(["oversized"], [[0x1000]], [[32_768]], 20_000)

    assert batches == []
    assert oversized_key == "oversized"


@pytest.mark.parametrize(
    ("capacity_pages", "active_workers", "expected"),
    [
        (8, 2, (2, True)),
        (4, 2, (1, True)),
        (3, 2, (1, False)),
        (1, 1, (1, False)),
    ],
    ids=[
        "two-page-batches",
        "minimum-pipelined-batch",
        "insufficient-for-two-reservations",
        "one-page",
    ],
)
def test_staging_batch_limits_keep_two_reservations_within_existing_capacity(
    capacity_pages: int,
    active_workers: int,
    expected: tuple[int, bool],
) -> None:
    assert _staging_batch_limits(capacity_pages, active_workers) == expected


class _FakeCopy:
    def __init__(self, staging: _FakeStaging, reservation_id: int, direction: str) -> None:
        self.staging = staging
        self.reservation_id = reservation_id
        self.direction = direction
        self.wait_count = 0

    def wait(self) -> None:
        self.wait_count += 1
        self.staging.copying.pop(self.reservation_id)
        self.staging.events.append(("copy_wait", self.reservation_id, self.direction))
        if self.reservation_id in self.staging.fail_copy_wait_ids:
            raise RuntimeError("fake DMA copy failed")


class _FakeStaging:
    def __init__(self, capacity_pages: int) -> None:
        self.layout = SimpleNamespace(capacity_pages=capacity_pages)
        self.active: dict[int, SimpleNamespace] = {}
        self.copying: dict[int, _FakeCopy] = {}
        self.transporting: set[int] = set()
        self.events: list[tuple] = []
        self.copied_routes: list[tuple[int, dict]] = []
        self.fail_copy_wait_ids: set[int] = set()
        self.next_identifier = 0
        self.max_active = 0

    def acquire(self, page_count: int, *, timeout: float) -> SimpleNamespace:
        del timeout
        free_slots = [
            slot
            for slot in range(self.layout.capacity_pages)
            if slot
            not in {
                reserved for reservation in self.active.values() for reserved in reservation.indices
            }
        ]
        assert len(free_slots) >= page_count, "pipeline exceeded the configured staging capacity"
        identifier = self.next_identifier
        self.next_identifier += 1
        reservation = SimpleNamespace(identifier=identifier, indices=tuple(free_slots[:page_count]))
        self.active[identifier] = reservation
        self.max_active = max(self.max_active, len(self.active))
        self.events.append(("acquire", identifier))
        return reservation

    def copy_pages(self, cache, routes: dict, reservation, *, to_host: bool) -> _FakeCopy:
        del cache
        assert reservation.identifier in self.active
        assert reservation.identifier not in self.transporting
        direction = "d2h" if to_host else "h2d"
        copy = _FakeCopy(self, reservation.identifier, direction)
        self.copying[reservation.identifier] = copy
        self.copied_routes.append((reservation.identifier, routes))
        self.events.append(("copy_submit", reservation.identifier, direction))
        return copy

    def begin_transport(self, reservation) -> None:
        assert reservation.identifier not in self.copying, (
            "transport overlapped a copy on one reservation"
        )
        assert reservation.identifier not in self.transporting
        self.transporting.add(reservation.identifier)
        self.events.append(("transport_begin", reservation.identifier))

    def complete_transport(self, reservation) -> None:
        self.transporting.remove(reservation.identifier)
        self.events.append(("transport_complete", reservation.identifier))

    def release(self, reservation) -> None:
        assert reservation.identifier not in self.copying, (
            "released a reservation with DMA in flight"
        )
        assert reservation.identifier not in self.transporting, (
            "released a reservation with Store I/O in flight"
        )
        self.active.pop(reservation.identifier)
        self.events.append(("release", reservation.identifier))


class _DirectPointerIO:
    def ensure_safe(self) -> None:
        pass

    def run_pointer_io(self, _owner, _regions, operation, validate, _operation_name):
        return validate(operation())


class _FakeStore:
    def __init__(self, staging: _FakeStaging) -> None:
        self.staging = staging
        self.put_results: dict[str, list[int]] = {}
        self.get_results: dict[str, list[int]] = {}
        self.put_pending_expectations: list[bool] = []

    def batch_put_from_multi_buffers(self, keys, _addresses, _sizes, _config):
        reservation_id = next(iter(self.staging.transporting))
        pending = set(self.staging.copying)
        assert reservation_id not in pending
        if self.put_pending_expectations:
            expected_pending = self.put_pending_expectations.pop(0)
            assert bool(pending) is expected_pending
        self.staging.events.append(("put_start", keys[0], reservation_id))
        results = self.put_results.get(keys[0], [0] * len(keys))
        self.staging.events.append(("put_end", keys[0], reservation_id))
        return results

    def batch_get_into_multi_buffers(self, keys, _addresses, sizes):
        reservation_id = next(iter(self.staging.transporting))
        assert reservation_id not in self.staging.copying
        pending = set(self.staging.copying)
        assert all(identifier != reservation_id for identifier in pending)
        self.staging.events.append(("get_start", keys[0], reservation_id, bool(pending)))
        default = [sum(size) for size in sizes]
        results = [
            value
            for key, capacity in zip(keys, default, strict=True)
            for value in self.get_results.get(key, [capacity])
        ]
        self.staging.events.append(("get_end", keys[0], reservation_id))
        return results


def _pipeline_worker(capacity_pages: int, *, pointer_io=None):
    worker = object.__new__(FuriosaMooncakeStoreWorker)
    cache = object()
    staging = _FakeStaging(capacity_pages)
    store = _FakeStore(staging)
    worker._cache = cache
    worker._staging = staging
    worker._closed = False
    worker._closing = False
    worker._pipeline_enabled = True
    worker._max_batch_pages = 1
    worker._pointer_io = pointer_io or _DirectPointerIO()
    worker._require_staging = lambda: (cache, staging)
    worker._page_routes = lambda operations, slots: {
        0: tuple(
            (operation.block_id, slot) for operation, slot in zip(operations, slots, strict=True)
        )
    }
    worker._buffer_values = lambda _staging, operations, slots: (
        [[slot] for _operation, slot in zip(operations, slots, strict=True)],
        [[1] for _operation in operations],
    )
    worker._staging_region = object()
    worker._record_operation = lambda *args, **kwargs: None
    worker._report_load_errors = lambda block_ids: worker.load_errors.update(block_ids)
    worker.load_errors = set()
    worker.store = store
    worker.store_replicate_config = object()
    worker.enable_group_semantics = False
    worker._supports_group_ids = False
    worker.disk_offload_buffer_budget_bytes = None
    return worker, staging, store


def _page_operations(count: int) -> list[_PageOperation]:
    return [
        _PageOperation(0, index, f"key-{index}", index, index + 1, f"hash-{index}")
        for index in range(count)
    ]


@pytest.mark.feature("Shared prompt-prefix storage (Mooncake Store)")
def test_put_pipeline_submits_next_dma_before_current_put_and_stays_depth_two() -> None:
    worker, staging, store = _pipeline_worker(2)
    store.put_pending_expectations = [True, True, False]

    assert worker._put_pages(_page_operations(3))

    events = staging.events
    next_copy = events.index(("copy_submit", 1, "d2h"))
    first_put_start = next(
        i for i, event in enumerate(events) if event[0:2] == ("put_start", "key-0")
    )
    first_put_end = next(i for i, event in enumerate(events) if event[0:2] == ("put_end", "key-0"))
    next_copy_wait = events.index(("copy_wait", 1, "d2h"))
    assert next_copy < first_put_start < first_put_end < next_copy_wait
    assert staging.max_active == 2
    assert not staging.active
    assert not staging.copying
    assert not staging.transporting


def test_get_pipeline_overlaps_next_get_with_h2d_and_preserves_partial_results() -> None:
    worker, staging, store = _pipeline_worker(2)
    store.get_results["key-1"] = [0]

    assert not worker._get_pages("request", _page_operations(3))

    events = staging.events
    first_h2d = events.index(("copy_submit", 0, "h2d"))
    second_get_start = next(
        i for i, event in enumerate(events) if event[0:2] == ("get_start", "key-1")
    )
    second_get_end = next(i for i, event in enumerate(events) if event[0:2] == ("get_end", "key-1"))
    first_h2d_wait = events.index(("copy_wait", 0, "h2d"))
    assert first_h2d < second_get_start < second_get_end < first_h2d_wait
    assert worker.load_errors == {1}
    assert [routes for _reservation, routes in staging.copied_routes] == [
        {0: ((0, 0),)},
        {0: ((2, 0),)},
    ]
    assert staging.max_active == 2
    assert not staging.active
    assert not staging.copying
    assert not staging.transporting


@pytest.mark.parametrize(
    ("capacity_pages", "operation_count", "pipeline_enabled"),
    [(2, 1, True), (1, 2, False)],
    ids=["single-batch", "capacity-fallback"],
)
def test_put_sequential_fallback_waits_for_copy_before_store(
    capacity_pages: int,
    operation_count: int,
    pipeline_enabled: bool,
) -> None:
    worker, staging, store = _pipeline_worker(capacity_pages)
    worker._pipeline_enabled = pipeline_enabled
    store.put_pending_expectations = [False] * operation_count

    assert worker._put_pages(_page_operations(operation_count))

    events = staging.events
    for identifier in range(operation_count):
        copy_wait = events.index(("copy_wait", identifier, "d2h"))
        put_start = next(
            i for i, event in enumerate(events) if event[0:2] == ("put_start", f"key-{identifier}")
        )
        assert copy_wait < put_start
    assert staging.max_active <= 1


def _capture_retained_owners(monkeypatch) -> list[object]:
    """Capture the lifetime root retained after uncertain pointer I/O."""
    retained: list[object] = []
    monkeypatch.setattr(
        mooncake_module,
        "retain_until_exit",
        lambda owner, _regions=(): retained.append(owner),
    )
    return retained


def test_put_unconfirmed_io_drains_prefetch_and_retains_uncertain_reservation(
    monkeypatch,
) -> None:
    retained = _capture_retained_owners(monkeypatch)
    guard = MooncakeIOGuard()
    worker, staging, store = _pipeline_worker(2, pointer_io=guard)
    store.put_results["key-0"] = []

    with pytest.raises(UnconfirmedMooncakeIO):
        worker._put_pages(_page_operations(2))

    retained_id = next(iter(staging.transporting))
    assert set(staging.active) == {retained_id}
    assert staging.copying == {}
    # The worker owns HostStaging, which owns the registered host buffers.
    assert retained == [worker]
    assert worker._staging is staging
    assert ("copy_wait", 1, "d2h") in staging.events


def test_get_unconfirmed_io_drains_prior_h2d_and_retains_uncertain_reservation(
    monkeypatch,
) -> None:
    retained = _capture_retained_owners(monkeypatch)
    guard = MooncakeIOGuard()
    worker, staging, store = _pipeline_worker(2, pointer_io=guard)
    store.get_results["key-1"] = []

    with pytest.raises(UnconfirmedMooncakeIO):
        worker._get_pages("request", _page_operations(2))

    retained_id = next(iter(staging.transporting))
    assert set(staging.active) == {retained_id}
    assert staging.copying == {}
    assert retained == [worker]
    assert worker._staging is staging
    assert ("copy_wait", 0, "h2d") in staging.events


def test_get_copy_failure_reports_failed_and_not_yet_copied_pages() -> None:
    worker, staging, _store = _pipeline_worker(2)
    staging.fail_copy_wait_ids.add(0)

    with pytest.raises(RuntimeError, match="fake DMA copy failed"):
        worker._get_pages("request", _page_operations(2))

    assert worker.load_errors == {0, 1}
    assert [routes for _reservation, routes in staging.copied_routes] == [{0: ((0, 0),)}]
    assert staging.active == {}
    assert staging.copying == {}
    assert staging.transporting == set()


def test_store_prefix_namespaces_engine_bytes_and_is_idempotent() -> None:
    cache_config = SimpleNamespace(
        get_resolved_kv_cache_layout=lambda: SimpleNamespace(name="LBHNC"),
        cache_dtype="bfloat16",
    )
    transfer = SimpleNamespace(kv_connector_extra_config={"cache_prefix": "team"})
    config = SimpleNamespace(
        kv_transfer_config=transfer,
        cache_config=cache_config,
        parallel_config=SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=1),
    )
    kv_cache_config = SimpleNamespace(kv_cache_groups=[])

    _namespace_cache_prefix(config, kv_cache_config)
    prefix = transfer.kv_connector_extra_config["cache_prefix"]
    assert prefix.startswith("furiosa-engine-page-v1-")
    assert prefix.endswith(":team")

    _namespace_cache_prefix(config, kv_cache_config)
    assert transfer.kv_connector_extra_config["cache_prefix"] == prefix


def test_filesystem_secondary_tier_accepts_only_filesystem() -> None:
    assert offload_spec._tier_factory_config({"type": "fs"})["module_path"] == (
        "furiosa_opt_vllm.offload.storage"
    )
    with pytest.raises(ValueError, match="native Mooncake Store connector"):
        offload_spec._tier_factory_config({"type": "mooncake"})


def test_plugin_mooncake_extras_match_across_frameworks() -> None:
    root = Path(__file__).resolve().parents[3]
    manifests = [
        root / "integrations/furiosa-opt-vllm/pyproject.toml",
        root / "integrations/furiosa-opt-sglang/pyproject.toml",
    ]
    requirement_sets = [
        tomllib.loads(path.read_text())["project"]["optional-dependencies"]["mooncake"]
        for path in manifests
    ]
    assert requirement_sets[0] == requirement_sets[1]
    assert requirement_sets[0] == ["mooncake-transfer-engine-non-cuda>=0.3.12,<0.4.0"]


def test_save_progress_rewinds_when_reused_request_id_has_new_hashes() -> None:
    worker = object.__new__(FuriosaMooncakeStoreWorker)
    worker.coord = SimpleNamespace(lcm_block_size=16)
    worker._save_locks = (threading.Lock(),)
    worker._state_lock = threading.Lock()
    worker._saved_offsets = {"request": 16}
    worker._saved_hashes = {"request": (b"old-prompt",)}
    observed_start: list[int] = []

    def operations(_request, *, load: bool, save_start: int):
        assert not load
        observed_start.append(save_start)
        return []

    worker._operations = operations
    request = SimpleNamespace(
        req_id="request",
        block_hashes=[b"new-prompt"],
        token_len_chunk=16,
    )

    assert worker._store_request(request)
    assert observed_start == [0]
    assert worker._saved_offsets["request"] == 16
    assert worker._saved_hashes["request"] == (b"new-prompt",)


def test_save_progress_keeps_offset_when_hashes_extend_same_prompt() -> None:
    worker = object.__new__(FuriosaMooncakeStoreWorker)
    worker.coord = SimpleNamespace(lcm_block_size=8)
    worker._save_locks = (threading.Lock(),)
    worker._state_lock = threading.Lock()
    worker._saved_offsets = {"request": 16}
    worker._saved_hashes = {"request": (b"prompt",)}
    observed_start: list[int] = []
    worker._operations = lambda _request, *, load, save_start: (
        observed_start.append(save_start) or []
    )
    request = SimpleNamespace(
        req_id="request",
        block_hashes=[b"prompt", b"next"],
        token_len_chunk=24,
    )

    assert worker._store_request(request)
    assert observed_start == [16]


@pytest.mark.parametrize(("token_len", "aligned_len"), [(10, 0), (20, 16), (31, 16), (32, 32)])
def test_store_progress_advances_only_to_upstream_lcm_boundary(token_len, aligned_len) -> None:
    worker = object.__new__(FuriosaMooncakeStoreWorker)
    worker.coord = SimpleNamespace(lcm_block_size=16)
    worker.token_dbs = ()
    worker._kv_cache_groups = ()
    worker._save_locks = (threading.Lock(),)
    worker._state_lock = threading.Lock()
    worker._saved_offsets = {}
    worker._saved_hashes = {}
    observed_store_lengths: list[int] = []
    worker.coord.store_mask = lambda length, *_args, **_kwargs: (
        observed_store_lengths.append(length) or ()
    )
    request = SimpleNamespace(
        req_id="request",
        block_hashes=(),
        token_len_chunk=token_len,
        num_prompt_tokens=token_len,
        block_ids=(),
    )

    assert worker._store_request(request)
    assert worker._saved_offsets.get("request", 0) == aligned_len
    assert observed_store_lengths == ([] if aligned_len == 0 else [aligned_len])


def test_native_connector_inherits_upstream_store_policy() -> None:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.connector import (
        MooncakeStoreConnector,
    )

    assert issubclass(FuriosaMooncakeStoreConnector, MooncakeStoreConnector)
