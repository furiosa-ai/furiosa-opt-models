"""SGLang's cache hooks copy the token rows it selects to and from the engine cache."""

import subprocess
import sys
from collections.abc import Sequence

import pytest


@pytest.mark.parametrize(
    ("slots", "pages"),
    [(range(16, 32), [1]), ([*range(48, 64), *range(16, 32)], [3, 1]), ([], [])],
    ids=["one", "out-of-order", "none"],
)
def test_hierarchical_cache_moves_whole_pages(slots: Sequence[int], pages: list[int]) -> None:
    """SGLang's hierarchical cache names the pages it moves by their token slots, in its order."""
    import torch

    from furiosa_opt_sglang import offload

    assert offload.pages(torch.tensor(list(slots), dtype=torch.int64), 16) == pages


def test_hierarchical_cache_requires_positive_page_size() -> None:
    import torch

    from furiosa_opt_sglang import offload

    with pytest.raises(ValueError, match="page size must be positive"):
        _ = offload.pages(torch.empty(0, dtype=torch.int64), 0)


def test_engine_generation_waits_for_hicache_load_completion(monkeypatch) -> None:
    from threading import Lock
    from unittest.mock import Mock

    from furiosa_opt_sglang import cache as cache_module

    operation = Mock(operation_id=7)
    operation.done.side_effect = [False, False, True]
    operation.finish_event.query.side_effect = [False, True]
    cache = cache_module.Cache.__new__(cache_module.Cache)
    cache._hicache_load_lock = Lock()
    cache._latest_hicache_load_operation = operation
    sleep = Mock()
    monkeypatch.setattr(cache_module.time, "sleep", sleep)

    cache.wait_for_hicache_load(0)

    assert operation.done.call_count == 3
    operation.synchronize.assert_called_once_with()
    assert operation.finish_event.query.call_count == 2
    operation.finish_event.synchronize.assert_called_once_with()
    assert sleep.call_count == 3


def test_engine_generation_waits_for_latest_hicache_load_without_batch_index(monkeypatch) -> None:
    from threading import Lock
    from unittest.mock import Mock

    from furiosa_opt_sglang import cache as cache_module

    operation = Mock(operation_id=11)
    operation.done.side_effect = [False, True]
    operation.finish_event.query.side_effect = [False, True]
    cache = cache_module.Cache.__new__(cache_module.Cache)
    cache._hicache_load_lock = Lock()
    cache._latest_hicache_load_operation = operation
    sleep = Mock()
    monkeypatch.setattr(cache_module.time, "sleep", sleep)

    cache.wait_for_hicache_load(-1)

    assert operation.done.call_count == 2
    operation.synchronize.assert_called_once_with()
    assert operation.finish_event.query.call_count == 2
    operation.finish_event.synchronize.assert_called_once_with()
    assert sleep.call_count == 2


def test_engine_generation_rejects_consumer_without_registered_load_operation() -> None:
    from threading import Lock

    from furiosa_opt_sglang.cache import Cache

    cache = Cache.__new__(Cache)
    cache._hicache_load_lock = Lock()
    cache._latest_hicache_load_operation = None

    with pytest.raises(RuntimeError, match="without a registered Furiosa transfer operation"):
        cache.wait_for_hicache_load(0)


def test_engine_generation_skips_hicache_wait_without_a_consumer() -> None:
    from threading import Lock

    from furiosa_opt_sglang.cache import Cache

    cache = Cache.__new__(Cache)
    cache._hicache_load_lock = Lock()
    cache._latest_hicache_load_operation = None

    cache.wait_for_hicache_load(-1)

    assert cache._latest_hicache_load_operation is None


@pytest.mark.parametrize("coalescing", [False, True], ids=["direct", "coalesced"])
def test_layer_load_callbacks_submit_one_copy_per_layer(coalescing: bool) -> None:
    from threading import Lock

    import torch

    from furiosa_opt_sglang.offload import Host

    class Copy:
        def __init__(self) -> None:
            self.wait_count = 0

        def wait(self) -> None:
            self.wait_count += 1

    class Copier:
        def __init__(self) -> None:
            self.calls = []
            self.copy = Copy()

        def copy_in(self, pages, host_cache, *, coalesce=False, layer_id=None):
            self.calls.append((pages, host_cache, coalesce, layer_id))
            return self.copy

    host = Host.__new__(Host)
    host.page_size = 2
    host.page_num = 8
    host._host_page_locks = [Lock() for _ in range(host.page_num)]
    host._copier_submit_lock = Lock()
    host._host_page_copies = [[] for _ in range(host.page_num)]
    host.layer_num = 2
    host.coalescing = coalescing
    host.host_cache = object()
    host.copier = Copier()
    host.engine_group_indices = (0,)
    host_indices = torch.tensor([4, 5], dtype=torch.int64)
    device_indices = torch.tensor([2, 3], dtype=torch.int64)

    host.load_to_device_per_layer(None, host_indices, device_indices, 0, "cpu")
    host.load_to_device_per_layer(None, host_indices, device_indices, 1, "cpu")

    assert host.copier.calls == [
        ([(2, [(0, 1)])], host.host_cache, coalescing, 0),
        ([(2, [(0, 1)])], host.host_cache, coalescing, 1),
    ]
    assert host.copier.copy.wait_count == 2


def test_async_layer_copies_can_be_settled_individually() -> None:
    from threading import Lock, local

    import torch

    from furiosa_opt_sglang.offload import Host

    class Copy:
        def wait(self) -> None:
            pass

    class Copier:
        def __init__(self) -> None:
            self.copies = [Copy(), Copy()]

        def copy_in(self, pages, host_cache, *, coalesce=False, layer_id=None):
            return self.copies[layer_id]

    host = Host.__new__(Host)
    host.page_size = 2
    host.page_num = 8
    host._host_page_locks = [Lock() for _ in range(host.page_num)]
    host._copier_submit_lock = Lock()
    host._host_page_copies = [[] for _ in range(host.page_num)]
    host.layer_num = 2
    host.coalescing = False
    host.host_cache = object()
    host.copier = Copier()
    host.engine_group_indices = (0,)
    host._copy_batch = local()
    host.begin_async_copy_batch()
    host_indices = torch.tensor([4, 5], dtype=torch.int64)
    device_indices = torch.tensor([2, 3], dtype=torch.int64)

    host.load_to_device_per_layer(None, host_indices, device_indices, 0, "cpu")
    host.load_to_device_per_layer(None, host_indices, device_indices, 1, "cpu")

    assert host.finish_layer_copy_batch(0) == [host.copier.copies[0]]
    assert host.finish_layer_copy_batch(1) == [host.copier.copies[1]]
    assert host.finish_async_copy_batch() == []


def test_host_page_reallocation_waits_for_prior_copy(monkeypatch) -> None:
    from threading import Event, Lock, Thread

    import torch
    from sglang.srt.mem_cache.pool_host import HostKVCache

    from furiosa_opt_sglang.offload import Host

    class Copy:
        def __init__(self) -> None:
            self.release = Event()
            self.waiting = Event()

        def done(self) -> bool:
            return self.release.is_set()

        def wait(self) -> None:
            self.waiting.set()
            self.release.wait()

    copy = Copy()
    host = Host.__new__(Host)
    host.page_size = 2
    host.page_num = 4
    host._host_page_locks = [Lock() for _ in range(host.page_num)]
    host._copier_submit_lock = Lock()
    host._host_page_copies = [[] for _ in range(host.page_num)]
    host._submit_host_page_copy([1], writes_host=False, submit=lambda: copy)

    allocation_started = Event()
    monkeypatch.setattr(
        HostKVCache,
        "alloc",
        lambda self, need_size: (allocation_started.set(), torch.tensor([2, 3]))[1],
    )
    result: list[torch.Tensor | None] = []
    allocator = Thread(target=lambda: result.append(host.alloc(2)))
    allocator.start()
    try:
        assert allocation_started.wait(timeout=1)
        assert copy.waiting.wait(timeout=1)
        assert allocator.is_alive()
    finally:
        copy.release.set()
        allocator.join(timeout=1)

    assert not allocator.is_alive()
    assert result[0] is not None and result[0].tolist() == [2, 3]
    assert host._host_page_copies[1] == []


def test_async_completion_event_waits_for_operation_and_propagates_failure() -> None:
    from threading import Event

    from furiosa_opt_sglang import transfer

    class CpuEvent:
        def query(self) -> bool:
            # torch.cpu.Event.query() reports ready unconditionally.
            return True

        def synchronize(self) -> None:
            pass

    operation = object.__new__(transfer._TransferOperation)
    operation._completed = Event()
    operation.result = transfer._TransferResult()
    completion = transfer._CompletionEvent(CpuEvent(), operation)

    assert not completion.query()
    operation._completed.set()
    assert completion.query()

    failed_operation = object.__new__(transfer._TransferOperation)
    failed_operation._completed = Event()
    failed_operation.result = transfer._TransferResult()
    failed_operation.result.fail(RuntimeError("DMA failed"))
    failed_completion = transfer._CompletionEvent(CpuEvent(), failed_operation)
    with pytest.raises(RuntimeError, match="Furiosa cache DMA failed"):
        _ = failed_completion.query()


def test_queued_host_page_transfers_reserve_opposite_lane_order(monkeypatch) -> None:
    """Opposite worker lanes preserve host-page order from API submission through completion."""
    from contextlib import contextmanager
    from threading import Event, Lock, Thread

    import torch
    from sglang.srt.mem_cache.l2_transfer import L2Transfer
    from sglang.srt.mem_cache.pool_host import HostKVCache

    from furiosa_opt_sglang import transfer
    from furiosa_opt_sglang.offload import Host

    class DeviceEvent:
        def __init__(self, on_wait=None) -> None:
            self.on_wait = on_wait

        def record(self) -> None:
            pass

        def wait(self, stream) -> None:
            if self.on_wait is not None:
                self.on_wait()
                self.on_wait = None

        def synchronize(self) -> None:
            pass

    class Lane:
        instances = []

        def __init__(self, name: str) -> None:
            self.operations = []
            self.instances.append(self)

        def submit(self, operation) -> None:
            self.operations.append(operation)

        def shutdown(self) -> None:
            pass

    class DeviceModule:
        @staticmethod
        def Event() -> DeviceEvent:
            return DeviceEvent()

        @staticmethod
        @contextmanager
        def stream(stream):
            yield

    class L2Engine:
        io_backend = "kernel"
        device_to_host_stream = object()
        host_to_device_stream = object()

        def _start_event(self, event):
            return event or DeviceEvent()

    monkeypatch.setattr(transfer, "device_module", DeviceModule)
    monkeypatch.setattr(
        transfer, "make_timing_event_pair", lambda: (DeviceEvent(), DeviceEvent(), False)
    )
    monkeypatch.setattr(transfer, "_TransferLane", Lane)
    host = Host.__new__(Host)
    host.page_size = 2
    host.page_num = 4
    host._host_page_locks = [Lock() for _ in range(host.page_num)]
    host._host_page_copies = [[] for _ in range(host.page_num)]
    host_indices = torch.tensor([2, 3], dtype=torch.int64)
    device_indices = torch.tensor([4, 5], dtype=torch.int64)
    async_engine = transfer.AsyncL2TransferEngine(L2Engine())
    transfer_info = L2Transfer(host, object(), host_indices, device_indices)
    transfer_list = [transfer_info]
    async_engine.submit_device_to_host(transfer_list)
    producer_event = DeviceEvent(lambda: device_indices.copy_(torch.tensor([6, 7])))
    async_engine.submit_host_to_device(
        transfer_list, transfer_layer_id_max=1, start_event=producer_event
    )
    device_to_host = async_engine._device_to_host_lane.operations[0]
    host_to_device = async_engine._host_to_device_lane.operations[0]
    queued_store = device_to_host.reservations[0][1]
    queued_load = host_to_device.reservations[0][1]

    allocation_started = Event()
    monkeypatch.setattr(
        HostKVCache,
        "alloc",
        lambda self, need_size: (allocation_started.set(), host_indices)[1],
    )
    allocated: list[torch.Tensor | None] = []
    allocator = Thread(target=lambda: allocated.append(host.alloc(2)))
    load_waiting = Event()
    load_finished = Event()

    def wait_for_store() -> None:
        load_waiting.set()
        queued_load.wait_dependencies()
        load_finished.set()

    loader = Thread(target=wait_for_store)
    allocator.start()
    loader.start()
    try:
        assert allocation_started.wait(timeout=1)
        assert load_waiting.wait(timeout=1)
        assert not load_finished.wait(timeout=0.05)
        assert allocator.is_alive()
        assert loader.is_alive()
        queued_store.finish(None)
        assert load_finished.wait(timeout=1)
    finally:
        device_to_host.mark_completed()
        assert load_finished.wait(timeout=1)
        host_to_device.mark_completed()
        allocator.join(timeout=1)
        loader.join(timeout=1)
        async_engine.shutdown()

    assert not allocator.is_alive()
    assert not loader.is_alive()
    assert load_finished.is_set()
    assert allocated[0] is not None and allocated[0].tolist() == [2, 3]
    host_indices.zero_()
    device_indices.zero_()
    transfer_list.clear()
    assert len(device_to_host.transfers) == 1
    assert device_to_host.transfers[0].host_indices.tolist() == [2, 3]
    assert device_to_host.transfers[0].device_indices.tolist() == [4, 5]
    assert len(host_to_device.transfers) == 1
    assert host_to_device.transfers[0].host_indices.tolist() == [2, 3]
    assert host_to_device.transfers[0].device_indices.tolist() == [6, 7]
    assert queued_store.page_ids == frozenset({1})
    assert queued_load.page_ids == frozenset({1})


def test_host_page_reallocation_drains_all_copies_before_freeing_on_error(monkeypatch) -> None:
    from threading import Event, Lock, Thread

    import torch
    from sglang.srt.mem_cache.pool_host import HostKVCache

    from furiosa_opt_sglang.offload import Host

    class Copy:
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail
            self.release = Event()
            self.waiting = Event()

        def done(self) -> bool:
            return self.fail or self.release.is_set()

        def wait(self) -> None:
            self.waiting.set()
            if self.fail:
                raise RuntimeError("copy failed after completion")
            assert self.release.wait(timeout=2)

    host = Host.__new__(Host)
    host.page_size = 2
    host.page_num = 4
    host._host_page_locks = [Lock() for _ in range(host.page_num)]
    host._copier_submit_lock = Lock()
    failed = Copy(fail=True)
    pending = Copy()
    host._host_page_copies = [[], [(False, failed), (True, pending)], [], []]

    allocation_started = Event()
    monkeypatch.setattr(
        HostKVCache,
        "alloc",
        lambda self, need_size: (allocation_started.set(), torch.tensor([2, 3]))[1],
    )
    freed: list[torch.Tensor] = []

    def free(self, indices: torch.Tensor) -> int:
        freed.append(indices.clone())
        return len(indices)

    monkeypatch.setattr(HostKVCache, "free", free)
    errors: list[BaseException] = []

    def allocate() -> None:
        try:
            host.alloc(2)
        except BaseException as error:
            errors.append(error)

    allocator = Thread(target=allocate)
    allocator.start()
    try:
        assert allocation_started.wait(timeout=1)
        assert failed.waiting.wait(timeout=1)
        assert pending.waiting.wait(timeout=1)
        assert allocator.is_alive()
        assert freed == []
    finally:
        pending.release.set()
        allocator.join(timeout=1)

    assert not allocator.is_alive()
    assert len(errors) == 1 and str(errors[0]) == "copy failed after completion"
    assert len(freed) == 1 and freed[0].tolist() == [2, 3]
    assert host._host_page_copies[1] == []


def test_host_page_copy_waits_do_not_block_an_unrelated_page() -> None:
    from threading import Event, Lock, Thread

    from furiosa_opt_sglang.offload import Host

    class Copy:
        def __init__(self) -> None:
            self.release = Event()
            self.waiting = Event()

        def done(self) -> bool:
            return self.release.is_set()

        def wait(self) -> None:
            self.waiting.set()
            self.release.wait()

    host = Host.__new__(Host)
    host.page_size = 2
    host.page_num = 4
    host._host_page_locks = [Lock() for _ in range(host.page_num)]
    host._copier_submit_lock = Lock()
    host._host_page_copies = [[] for _ in range(host.page_num)]
    busy = Copy()
    host._submit_host_page_copy([0], writes_host=True, submit=lambda: busy)

    waiter = Thread(target=lambda: host._wait_host_pages([0]))
    waiter.start()
    try:
        assert busy.waiting.wait(timeout=1)

        independent = host._submit_host_page_copy([1], writes_host=True, submit=lambda: Copy())
        assert independent is not None
    finally:
        busy.release.set()
        waiter.join(timeout=1)
    assert not waiter.is_alive()


def test_copier_submissions_are_serialized_across_pages() -> None:
    from threading import Event, Lock, Thread, current_thread

    from furiosa_opt_sglang.offload import Host

    class Copy:
        def done(self) -> bool:
            return False

        def wait(self) -> None:
            pass

    class SubmissionLock:
        def __init__(self) -> None:
            self.lock = Lock()
            self.second_blocked = Event()

        def __enter__(self):
            if current_thread().name == "second-submitter":
                if not self.lock.acquire(blocking=False):
                    self.second_blocked.set()
                    self.lock.acquire()
            else:
                self.lock.acquire()
            return self

        def __exit__(self, *_args: object) -> None:
            self.lock.release()

    host = Host.__new__(Host)
    host.page_num = 2
    host._host_page_locks = [Lock() for _ in range(host.page_num)]
    submission_lock = SubmissionLock()
    host._copier_submit_lock = submission_lock
    host._host_page_copies = [[] for _ in range(host.page_num)]
    first_entered = Event()
    release_first = Event()
    second_entered = Event()

    def first_submit() -> Copy:
        first_entered.set()
        assert release_first.wait(timeout=1)
        return Copy()

    def second_submit() -> Copy:
        second_entered.set()
        return Copy()

    def submit_second_page() -> None:
        host._submit_host_page_copy([1], writes_host=True, submit=second_submit)

    first = Thread(
        target=lambda: host._submit_host_page_copy([0], writes_host=True, submit=first_submit)
    )
    second = Thread(target=submit_second_page, name="second-submitter")
    first.start()
    try:
        assert first_entered.wait(timeout=1)
        second.start()
        assert submission_lock.second_blocked.wait(timeout=1)
        assert not second_entered.is_set()
    finally:
        release_first.set()
        first.join(timeout=1)
        if second.ident is not None:
            second.join(timeout=1)

    assert not first.is_alive()
    assert not second.is_alive()
    assert second_entered.is_set()


def test_transfer_enqueues_layers_before_waiting_and_signals_each_after_its_copy() -> None:
    _ = subprocess.run([sys.executable, __file__, "transfer-concurrency"], check=True, timeout=30)


def transfer_concurrency() -> None:
    import types
    from contextlib import nullcontext
    from pathlib import Path
    from threading import Event, Thread
    from types import SimpleNamespace

    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo / "integrations/furiosa-opt-sglang"))

    def package(name: str) -> types.ModuleType:
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
        return module

    package("sglang")
    package("sglang.srt")
    package("sglang.srt.mem_cache")
    l2_transfer = types.ModuleType("sglang.srt.mem_cache.l2_transfer")
    l2_transfer.L2TransferEngine = type("L2TransferEngine", (), {})
    l2_transfer.TransferCompletion = type("TransferCompletion", (), {})
    l2_transfer.device_module = SimpleNamespace(stream=lambda _stream: nullcontext())
    l2_transfer.make_timing_event_pair = lambda: None
    sys.modules[l2_transfer.__name__] = l2_transfer
    package("sglang.srt.mem_cache.pool_host")
    host_base = types.ModuleType("sglang.srt.mem_cache.pool_host.base")
    host_base.shared_host_layout_domains = lambda _pools: []
    sys.modules[host_base.__name__] = host_base

    from furiosa_opt_sglang import transfer

    events = []

    class Copy:
        def __init__(self, layer_id: int) -> None:
            self.layer_id = layer_id

        def wait(self) -> None:
            events.append(("copy", self.layer_id))

    class Host:
        def __init__(self) -> None:
            self.pending = {}

        def load_to_device_per_layer_physical(
            self, device_pool, host_indices, device_indices, layer_id, io_backend, *, is_draft
        ) -> None:
            events.append(("submit", layer_id))
            self.pending[layer_id] = [Copy(layer_id)]

        def finish_layer_copy_batch(self, layer_id: int) -> list[Copy]:
            return self.pending.pop(layer_id, [])

    host = Host()
    entry = SimpleNamespace(
        host_pool=host,
        layer_mapper=lambda layer_id: 1 - layer_id,
        device_pool=object(),
        host_indices=object(),
        device_indices=object(),
        is_draft=False,
    )
    operation = object.__new__(transfer._TransferOperation)
    operation.transfer_layer_id_max = 2
    operation.on_layer_done = lambda layer_id: events.append(("ready", layer_id))
    operation.engine = SimpleNamespace(io_backend="cpu")
    operation._failure = None
    operation._layer_copies = []

    operation._load_layers([entry])

    assert events == [("submit", 1), ("submit", 0)]

    operation._complete_layers()

    assert events == [
        ("submit", 1),
        ("submit", 0),
        ("copy", 1),
        ("ready", 0),
        ("copy", 0),
        ("ready", 1),
    ]

    class FailedCopy:
        def wait(self) -> None:
            events.append(("copy-error", 0))
            raise RuntimeError("DMA failed")

    events.clear()
    operation._layer_copies = [(0, [FailedCopy()]), (1, [Copy(1)])]
    operation._failure = None
    operation._complete_layers()

    assert events == [("copy-error", 0), ("copy", 1)]
    assert isinstance(operation._failure, RuntimeError)

    events.clear()
    copy_started = [Event(), Event()]
    release_copy = [Event(), Event()]
    layer_ready = [Event(), Event()]

    class GatedCopy:
        def __init__(self, layer_id: int) -> None:
            self.layer_id = layer_id

        def wait(self) -> None:
            events.append(("waiting", self.layer_id))
            copy_started[self.layer_id].set()
            assert release_copy[self.layer_id].wait(timeout=2)
            events.append(("copy", self.layer_id))

    class GatedHost:
        def __init__(self) -> None:
            self.pending = {}
            self.copies = []

        def begin_async_copy_batch(self) -> None:
            self.pending.clear()
            self.copies.clear()

        def load_to_device_per_layer_physical(
            self, device_pool, host_indices, device_indices, layer_id, io_backend, *, is_draft
        ) -> None:
            self.pending[layer_id] = [GatedCopy(layer_id)]

        def finish_layer_copy_batch(self, layer_id: int) -> list[GatedCopy]:
            return self.pending.pop(layer_id, [])

        def finish_async_copy_batch(self) -> list[GatedCopy]:
            copies = self.copies.copy()
            copies.extend(copy for layer_copies in self.pending.values() for copy in layer_copies)
            self.pending.clear()
            return copies

    gated_host = GatedHost()
    gated_entry = SimpleNamespace(
        host_pool=gated_host,
        layer_mapper=None,
        device_pool=object(),
        host_indices=object(),
        device_indices=object(),
        is_draft=False,
    )
    operation._failure = None
    operation._layer_copies = []
    gated_host.begin_async_copy_batch()
    operation._load_layers([gated_entry])
    operation.loading = True
    operation.stream = object()
    operation.transfers = [gated_entry]
    operation._prepared = []
    operation._copies = gated_host.finish_async_copy_batch()
    assert operation._copies == []
    operation.engine = SimpleNamespace(
        io_backend="cpu",
        _record_stream=lambda _transfers, _stream: events.append(("record-stream",)),
    )

    class FinishEvent:
        def record(self) -> None:
            events.append(("finish",))

    operation.finish_event = FinishEvent()
    operation._domains = []

    def publish_layer(layer_id: int) -> None:
        events.append(("ready", layer_id))
        layer_ready[layer_id].set()

    operation.on_layer_done = publish_layer
    completion = Thread(target=operation.complete)
    completion.start()
    try:
        assert copy_started[0].wait(timeout=1)
        release_copy[0].set()
        assert layer_ready[0].wait(timeout=1)
        assert copy_started[1].wait(timeout=1)
        assert not layer_ready[1].is_set()
    finally:
        for release in release_copy:
            release.set()
        completion.join(timeout=2)

    assert not completion.is_alive()
    assert layer_ready[1].is_set()
    assert events.index(("ready", 0)) < events.index(("waiting", 1))
    assert events.index(("ready", 1)) < events.index(("finish",))


def test_host_pages_use_one_pinned_allocation_each(monkeypatch) -> None:
    from furiosa_opt_sglang import offload
    from furiosa_opt_sglang.offload import Host

    class HostBufferPool:
        def __init__(self, buffer_bytes, buffer_count):
            self.args = (buffer_bytes, buffer_count)

    monkeypatch.setattr(offload.engine, "HostBufferPool", HostBufferPool, raising=False)
    host = Host.__new__(Host)
    host.storage_layout = type("Layout", (), {"buffer_bytes": 64})()
    host.page_num = 9

    assert host.init_kv_buffer() == [host.host_cache]
    assert host.host_cache.args == (64, 9)


def test_sglang_layout_does_not_replace_engine_storage_layout(monkeypatch) -> None:
    from types import SimpleNamespace

    import torch
    from sglang.srt.mem_cache.pool_host import HostKVCache

    from furiosa_opt_sglang import offload
    from furiosa_opt_sglang.offload import Host

    storage_layout = SimpleNamespace(layer_ranges=[[(0, 64)]], buffer_bytes=64)

    class Storage:
        spec = SimpleNamespace(groups=[SimpleNamespace(logical_group=0, layers=[0])])

        def layout(self):
            return storage_layout

    class Cache:
        storage = Storage()
        dtype = torch.float16
        layer_num = 1
        size = 32
        start_layer = 0
        end_layer = 1

    class Copier:
        def __init__(self, _storage):
            pass

    class HostBufferPool:
        @staticmethod
        def buffer_count_for_budget(_buffer_bytes, _budget_bytes):
            return 2

    monkeypatch.setattr(offload.engine, "Copier", Copier)
    monkeypatch.setattr(offload.engine, "HostBufferPool", HostBufferPool)
    monkeypatch.setattr(HostKVCache, "_allocate_host_buffer", lambda _self: None)

    host = Host(Cache(), ratio=0.5, size=0, page_size=16)

    assert host.layout == "page_first"
    assert host.storage_layout is storage_layout


@pytest.mark.parametrize(
    ("budget_mib", "page_mib", "expected_pages"),
    [(257, 20, 12), (260, 20, 13), (600, 60, 10)],
)
def test_sglang_host_capacity_uses_whole_pages_within_budget(
    monkeypatch,
    caplog,
    budget_mib: int,
    page_mib: int,
    expected_pages: int,
) -> None:
    from furiosa_opt_sglang import offload
    from furiosa_opt_sglang.offload import Host

    class HostBufferPool:
        @staticmethod
        def buffer_count_for_budget(buffer_bytes: int, budget_bytes: int) -> int:
            return budget_bytes // buffer_bytes

    monkeypatch.setattr(offload.engine, "HostBufferPool", HostBufferPool, raising=False)
    monkeypatch.setattr(offload.HostKVCache, "_allocate_host_buffer", lambda self: None)
    host = Host.__new__(Host)
    host.storage_layout = type("Layout", (), {"buffer_bytes": page_mib << 20})()
    host._host_budget_bytes = budget_mib << 20
    host.page_size = 16
    caplog.set_level("INFO", logger=offload.logger.name)

    host._allocate_host_buffer()

    assert host.page_num == expected_pages
    assert host.size == expected_pages * host.page_size
    assert f"{expected_pages} pages" in caplog.text


def test_sglang_coalescing_option_leaves_storage_config_unchanged() -> None:
    from furiosa_opt_sglang.offload import _take_coalescing_option

    options = {"coalescing": True, "file_storage_path": "/tmp/cache"}

    assert _take_coalescing_option(options) == (True, {"file_storage_path": "/tmp/cache"})
    assert options == {"coalescing": True, "file_storage_path": "/tmp/cache"}


@pytest.mark.parametrize("backend", ["sim", "dynamic"])
def test_native_no_io_or_custom_storage_backend_passes_through(backend: str) -> None:
    from furiosa_opt_sglang.offload import _storage_backend_selection

    options = {"backend_option": "unchanged"}
    assert _storage_backend_selection(backend, options) == (backend, options)


def test_shared_memory_storage_rejects_process_local_engine_pages() -> None:
    from furiosa_opt_sglang.offload import _storage_backend_selection

    with pytest.raises(ValueError, match="'shm'.*requires a shared-memory HostKVCache"):
        _storage_backend_selection("shm", None)


def test_strategy_rejects_unsupported_backend_before_host_allocation(monkeypatch) -> None:
    from types import SimpleNamespace

    from furiosa_opt_sglang import offload
    from furiosa_opt_sglang.cache import Cache

    class Storage:
        @staticmethod
        def layout():
            return SimpleNamespace(buffer_bytes=64)

    cache = Cache.__new__(Cache)
    cache.storage = Storage()
    params = SimpleNamespace(mtp_draft_device_pools=(), tp_cache_group=object())
    monkeypatch.setattr(
        offload,
        "Host",
        lambda *_args, **_kwargs: pytest.fail("unsupported storage allocated a host pool"),
    )

    with pytest.raises(ValueError, match="'shm'.*requires a shared-memory HostKVCache"):
        offload.Strategy().build(
            cache=None,
            kvcache=cache,
            params=params,
            server_args=None,
            load_cache_event=None,
            storage_backend="shm",
        )


@pytest.mark.parametrize(
    ("backend", "backend_name", "module_path", "class_name"),
    [
        (
            "file",
            "furiosa_file",
            "furiosa_opt_sglang.storage",
            "FuriosaHiCacheFile",
        ),
        (
            "mooncake",
            "furiosa_mooncake",
            "furiosa_opt_sglang.mooncake",
            "FuriosaHiCacheMooncake",
        ),
        (
            "mori",
            "furiosa_mori",
            "furiosa_opt_sglang.umbp",
            "FuriosaHiCacheUMBPStore",
        ),
        (
            "seaweedfs",
            "furiosa_seaweedfs",
            "furiosa_opt_sglang.seaweedfs",
            "FuriosaHiCacheSeaweedFSStore",
        ),
        (
            "hf3fs",
            "furiosa_hf3fs",
            "furiosa_opt_sglang.hf3fs",
            "FuriosaHiCacheHF3FS",
        ),
        (
            "nixl",
            "furiosa_nixl",
            "furiosa_opt_sglang.nixl",
            "FuriosaHiCacheNixl",
        ),
    ],
)
def test_page_specific_storage_backends_use_furiosa_adapters(
    backend: str,
    backend_name: str,
    module_path: str,
    class_name: str,
) -> None:
    from furiosa_opt_sglang.offload import _storage_backend_selection

    options = {"backend_option": "unchanged"}
    selected, selected_options = _storage_backend_selection(backend, options, page_bytes=64)
    assert selected == "dynamic"
    expected_options = {
        "backend_option": "unchanged",
        "backend_name": backend_name,
        "module_path": module_path,
        "class_name": class_name,
        "interface_v1": 1,
    }
    if backend == "hf3fs":
        expected_options["furiosa_page_bytes"] = 64
    assert selected_options == expected_options


def test_dynamic_storage_controller_routes_to_page_adapter_methods(monkeypatch) -> None:
    from threading import Event
    from types import SimpleNamespace

    import torch
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
    )
    from sglang.srt.mem_cache.storage import StorageBackendFactory

    from furiosa_opt_sglang.offload import _storage_backend_selection

    backend_type, extra_config = _storage_backend_selection("file", None, page_bytes=64)
    calls: list[tuple[str, list[str]]] = []

    class Adapter:
        def register_mem_pool_host(self, _host_pool) -> None:
            pass

        def batch_get_v1(self, keys, _host_indices, _extra_info=None):
            calls.append(("get", keys))
            return [True] * len(keys)

        def batch_set_v1(self, keys, _host_indices, _extra_info=None):
            calls.append(("set", keys))
            return [True] * len(keys)

    adapter = Adapter()
    monkeypatch.setattr(
        StorageBackendFactory,
        "create_backend",
        classmethod(lambda _cls, *_args, **_kwargs: adapter),
    )

    controller = HybridCacheController.__new__(HybridCacheController)
    controller.enable_storage = False
    controller._stop_storage_threads = lambda: None
    controller._generate_storage_config = lambda _model, config: SimpleNamespace(
        is_mla_model=False,
        tp_rank=0,
        extra_config=config,
    )
    controller.storage_host_pool = object()
    controller.mem_pool_host = SimpleNamespace(size=64)
    controller.page_size = 1
    controller.host_memory_mode = "buffer_only"
    controller._create_sync_groups = lambda: []
    controller._destroy_sync_groups = lambda _groups: None
    controller._start_storage_threads = lambda: None
    controller.storage_stop_event = Event()

    controller.attach_storage_backend(backend_type, storage_backend_extra_config=extra_config)
    controller.page_get_func(object(), ["key-get"], torch.tensor([0]))
    controller.page_set_func(["key-set"], torch.tensor([0]))

    assert calls == [("get", ["key-get"]), ("set", ["key-set"])]


@pytest.mark.parametrize(
    ("backend", "reason"),
    [
        (
            "aibrix",
            "stores NCLD tensors.*no tested strided NCLD page bridge",
        ),
        ("eic", "separate contiguous _k/_v values.*one interleaved K/V region"),
        (
            "npu_memcache",
            "registers tensor roots and maps separate _k/_v pointers.*independent interleaved",
        ),
        (
            "simm",
            "registers one kv_buffer memory region.*contiguous per-component BlockViews",
        ),
        (
            "tensorcast",
            "separate contiguous K/V spans.*TensorcastHostTensorAllocator.*capacity and staging",
        ),
    ],
)
def test_data_storage_backends_without_engine_page_adapter_are_rejected(
    backend: str, reason: str
) -> None:
    from furiosa_opt_sglang.offload import _storage_backend_selection

    with pytest.raises(ValueError, match=f"backend {backend!r} is unsupported: .*{reason}"):
        _storage_backend_selection(backend, None)


def test_host_page_metadata_uses_pinned_regions_in_page_order() -> None:
    import torch

    from furiosa_opt_sglang.offload import Host

    class HostBufferPool:
        def regions(self):
            return [(0x1000, 32), (0x2000, 32), (0x3000, 32)]

    host = Host.__new__(Host)
    host.page_size = 4
    host.page_num = 3
    host.host_cache = HostBufferPool()

    assert host.get_page_buffer_meta(torch.tensor([8, 9, 10, 11, 0, 1, 2, 3])) == (
        [0x3000, 0x1000],
        [32, 32],
    )


def test_host_page_metadata_rejects_partial_or_invalid_pages() -> None:
    import torch

    from furiosa_opt_sglang.offload import Host

    class HostBufferPool:
        def regions(self):
            return [(0x1000, 32), (0x2000, 32)]

    host = Host.__new__(Host)
    host.page_size = 4
    host.page_num = 2
    host.host_cache = HostBufferPool()

    with pytest.raises(ValueError, match="whole pages"):
        host.get_page_buffer_meta(torch.tensor([0, 1, 2]))
    with pytest.raises(ValueError, match="consecutive token slots"):
        host.get_page_buffer_meta(torch.tensor([0, 2, 2, 3]))


def test_host_page_alignment_checks_each_allocated_region() -> None:
    from furiosa_opt_sglang.offload import Host

    class HostBufferPool:
        def __init__(self, regions):
            self._regions = regions

        def regions(self):
            return self._regions

    host = Host.__new__(Host)
    host.page_num = 2
    host.host_cache = HostBufferPool([(0x1000, 4096), (0x3000, 4096)])
    assert host.is_stride_page_aligned()
    host.host_cache = HostBufferPool([(0x1000, 4096), (0x3000, 2048)])
    assert not host.is_stride_page_aligned()


def test_nixl_uses_page_descriptors_and_holds_leases_to_completion(monkeypatch) -> None:
    import sys
    import types

    import torch

    nixl_package = types.ModuleType("nixl")
    nixl_package.__path__ = []
    nixl_api = types.ModuleType("nixl._api")
    nixl_api.nixl_agent = object()
    nixl_api.nixl_agent_config = object()
    nixl_api.nixlBind = types.SimpleNamespace(NIXL_THREAD_SYNC_STRICT=0)
    monkeypatch.setitem(sys.modules, "nixl", nixl_package)
    monkeypatch.setitem(sys.modules, "nixl._api", nixl_api)

    from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl

    from furiosa_opt_sglang.nixl import FuriosaHiCacheNixl
    from furiosa_opt_sglang.offload import Host

    state = {"active": 0, "registered": [], "deregistered": []}

    class Access:
        def __enter__(self):
            state["active"] += 1
            return memoryview(bytearray(16))

        def __exit__(self, *_):
            state["active"] -= 1

    class Buffer:
        def access(self):
            return Access()

    class HostBufferPool:
        def regions(self):
            return [(0x1000, 16), (0x2000, 16)]

        def buffer(self, index):
            return Buffer()

    host = Host.__new__(Host)
    host.layout = "page_first"
    host.page_size = 4
    host.page_num = 2
    host.kv_buffer = [object()]
    host.host_cache = HostBufferPool()

    class Agent:
        def deregister_memory(self, region):
            state["deregistered"].append(region)

    def pre_register(store, address, size, kind):
        assert kind.startswith("engine_page_")
        region = (address, size)
        store._host_regs.append(region)
        state["registered"].append(region)

    def native_batch_get(store, keys, host_indices, extra_info=None):
        assert state["active"] == 2
        key_list, buffers = store._batch_preprocess(keys, host_indices, "get")
        assert key_list == ["first_model", "second_model"]
        assert buffers == [(0x1000, 16), (0x2000, 16)]
        return [True, True]

    monkeypatch.setattr(HiCacheNixl, "_pre_register_host", pre_register)
    monkeypatch.setattr(HiCacheNixl, "batch_get_v1", native_batch_get)

    store = object.__new__(FuriosaHiCacheNixl)
    store.needs_page_alignment = False
    store.agent = Agent()
    store._host_regs = []
    store._l3_cleaner = None
    store._hybrid_pool_ctx = {}
    store.config_suffix = "_model"
    store.backup_skip = False
    store.register_mem_pool_host(host)
    assert state["registered"] == [(0x1000, 16), (0x2000, 16)]

    result = store.batch_get_v1(["first", "second"], torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]))
    assert result == [True, True]
    assert state["active"] == 0
    store.close()
    assert state["deregistered"] == list(reversed(state["registered"]))


def test_seaweedfs_reads_and_writes_through_engine_page_view(monkeypatch) -> None:
    import torch
    from sglang.srt.mem_cache.hicache_storage import PoolName

    from furiosa_opt_sglang.seaweedfs import FuriosaHiCacheSeaweedFSStore

    payload = bytearray(range(16))
    page = torch.frombuffer(payload, dtype=torch.uint8)

    class HostPool:
        def get_data_page(self, index, flat=True):
            assert (index, flat) == (0, True)
            return page

        def get_dummy_flat_data_page(self):
            raise AssertionError("engine-page read must not allocate a dummy page")

        def set_from_flat_data_page(self, index, data):
            raise AssertionError("engine-page read must not make a second host copy")

    store = FuriosaHiCacheSeaweedFSStore.__new__(FuriosaHiCacheSeaweedFSStore)
    seen = {}

    def get(key, target):
        seen["get"] = (key, target.data_ptr())
        target.fill_(0x5A)
        return target

    def set_(key, value=None, **kwargs):
        seen["set"] = (key, value.data_ptr())
        return True

    monkeypatch.setattr(store, "get", get)
    monkeypatch.setattr(store, "set", set_)

    assert store._read_page_v2(PoolName.KV, "prefix", HostPool(), 0)
    assert bytes(payload) == bytes([0x5A]) * len(payload)
    assert seen["get"] == ("prefix", page.data_ptr())

    assert store._write_page_v2(PoolName.KV, "prefix", HostPool(), 0)
    assert seen["set"] == ("prefix", page.data_ptr())


def test_hf3fs_uses_native_factory_and_keeps_flat_page_keys(monkeypatch) -> None:
    from types import SimpleNamespace

    import torch
    from sglang.srt.mem_cache.storage.hf3fs.storage_hf3fs import HiCacheHF3FS

    from furiosa_opt_sglang.hf3fs import FuriosaHiCacheHF3FS

    native = object.__new__(HiCacheHF3FS)
    factory_calls = []

    def from_env_config(cls, page_bytes, dtype, storage_config):
        factory_calls.append((page_bytes, dtype, storage_config))
        return native

    monkeypatch.setattr(HiCacheHF3FS, "from_env_config", classmethod(from_env_config))
    storage_config = SimpleNamespace(extra_config={"furiosa_page_bytes": 16})
    store = FuriosaHiCacheHF3FS(storage_config, {})
    assert store is native
    assert type(store) is FuriosaHiCacheHF3FS
    assert factory_calls == [(16, torch.uint8, storage_config)]

    backing = {0: bytearray(range(8)), 4: bytearray(range(8, 16))}

    class HostPool:
        page_size = 4
        dtype = torch.uint8

        def __init__(self):
            self.access_order = []
            self.host_cache = self

        def buffer(self, page):
            self.access_order.append(page)
            return self

        def access(self):
            return memoryview(backing[self.access_order[-1] * self.page_size])

        def _page_index(self, offset):
            return offset // self.page_size

    store.mem_pool_host = HostPool()
    keys, pages = store._batch_set_preprocess(
        ["second", "first"], torch.tensor([4, 5, 6, 7, 0, 1, 2, 3])
    )
    assert keys == ["second", "first"]
    assert store.mem_pool_host.access_order == [0, 1]
    assert [bytes(page.tolist()) for page in pages] == [
        bytes(range(8, 16)),
        bytes(range(8)),
    ]
    pages[0].fill_(0x33)
    assert backing[4] == bytes([0x33]) * 8


def test_umbp_registers_each_engine_region_once_and_uses_native_close() -> None:
    from furiosa_opt_sglang.umbp import FuriosaHiCacheUMBPStore

    class HostCache:
        def regions(self):
            return [(0x1000, 16), (0x2000, 16)]

    class HostPool:
        host_cache = HostCache()

    class Client:
        def __init__(self):
            self.registered = []
            self.flush_count = 0

        def is_distributed(self):
            return True

        def register_memory(self, address, size):
            self.registered.append((address, size))
            return True

        def flush(self):
            self.flush_count += 1
            return True

    store = object.__new__(FuriosaHiCacheUMBPStore)
    client = Client()
    store.client = client
    store._is_standalone_process = False
    store._disable_zero_copy_register = False
    store._registered_regions = set()
    assert store._register_host_buffer_for_zero_copy(HostPool())
    assert store._register_host_buffer_for_zero_copy(HostPool())
    assert client.registered == [(0x1000, 16), (0x2000, 16)]

    store.close()
    assert client.flush_count == 1
    assert store.client is None


def test_umbp_pointer_batch_holds_engine_page_access_until_completion() -> None:
    import torch
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig

    from furiosa_opt_sglang.umbp import FuriosaHiCacheUMBPStore

    class Buffer:
        def __init__(self, state):
            self.state = state

        class Access:
            def __init__(self, state):
                self.state = state

            def __enter__(self):
                self.state["active"] += 1
                return memoryview(bytearray(16))

            def __exit__(self, *_):
                self.state["active"] -= 1

        def access(self):
            return self.Access(self.state)

    class HostCache:
        def __init__(self, state):
            self.state = state

        def buffer(self, index):
            return Buffer(self.state)

        def regions(self):
            return [(0x1000, 16), (0x2000, 16)]

    class HostPool:
        page_size = 4

        def __init__(self, state):
            self.host_cache = HostCache(state)

        def get_page_buffer_meta(self, indices):
            return ([0x1000, 0x2000], [16, 16])

    state = {"active": 0}
    host = HostPool(state)

    class Client:
        def batch_get_into_ptr(self, keys, pointers, sizes):
            assert state["active"] == 2
            assert keys == ["one_0_kv", "two_0_kv"]
            assert pointers == [0x1000, 0x2000]
            assert sizes == [16, 16]
            return [True, False]

    store = FuriosaHiCacheUMBPStore.__new__(FuriosaHiCacheUMBPStore)
    store.client = Client()
    store.mem_pool_host = host
    store._kv_anchor_is_logical = False
    store._kv_anchor_is_page_envelope = True
    store.is_mla_backend = False
    store.mha_suffix = "0"
    store.config_prefix = None
    store._registered_regions = set()
    store.storage_config = HiCacheStorageConfig.__new__(HiCacheStorageConfig)

    results = store.batch_get_v1(["one", "two"], torch.tensor([0, 1, 2, 3, 4, 5, 6, 7]))
    assert results == [True, False]
    assert state["active"] == 0


def test_mooncake_storage_allows_coalesced_engine_restore() -> None:
    from threading import Lock

    import torch

    from furiosa_opt_sglang.offload import (
        Host,
        _storage_backend_selection,
        _take_coalescing_option,
    )

    coalescing, storage_options = _take_coalescing_option(
        {"coalescing": True, "local_hostname": "store.example"}
    )
    selected_backend, selected_options = _storage_backend_selection("mooncake", storage_options)
    assert coalescing is True
    assert selected_backend == "dynamic"
    assert selected_options == {
        "local_hostname": "store.example",
        "backend_name": "furiosa_mooncake",
        "module_path": "furiosa_opt_sglang.mooncake",
        "class_name": "FuriosaHiCacheMooncake",
        "interface_v1": 1,
    }

    class Copier:
        def __init__(self) -> None:
            self.copy_in_calls = []
            self.copy_out_calls = []

        def copy_in(self, pages, host_cache, *, coalesce=False, layer_id=None):
            self.copy_in_calls.append((pages, host_cache, coalesce, layer_id))
            return type("Copy", (), {"wait": lambda self: None})()

        def copy_out(self, pages, host_cache):
            self.copy_out_calls.append((pages, host_cache))
            return object()

    host = Host.__new__(Host)
    host.page_size = 2
    host.page_num = 8
    host._host_page_locks = [Lock() for _ in range(host.page_num)]
    host._copier_submit_lock = Lock()
    host._host_page_copies = [[] for _ in range(host.page_num)]
    host.layer_num = 1
    host.coalescing = coalescing
    host.host_cache = object()
    host.copier = Copier()
    host.engine_group_indices = (0,)
    host._submit_copy = lambda copy: None
    host_indices = torch.tensor([4, 5], dtype=torch.int64)
    device_indices = torch.tensor([2, 3], dtype=torch.int64)

    host.load_to_device_per_layer(None, host_indices, device_indices, 0, "cpu")
    host.backup_from_device_all_layer(None, host_indices, device_indices, "cpu")

    assert host.copier.copy_in_calls == [([(2, [(0, 1)])], host.host_cache, True, 0)]
    assert host.copier.copy_out_calls == [([(2, [(0, 1)])], host.host_cache)]


def test_transfer_payload_trace_correlates_host_and_device_layer_bytes(monkeypatch) -> None:
    from contextlib import contextmanager
    from types import SimpleNamespace

    from furiosa_opt_sglang import offload
    from furiosa_opt_sglang.offload import Host

    monkeypatch.setenv("FURIOSA_SGLANG_TRANSFER_TRACE", "1")
    events = []
    monkeypatch.setattr(
        offload, "trace_transfer", lambda event, **fields: events.append((event, fields))
    )

    class HostBuffer(bytearray):
        def __init__(self, size: int) -> None:
            super().__init__(size)

    class HbmSlice:
        def __init__(self, payload: bytes) -> None:
            self.payload = payload

        def to_host(self, host: HostBuffer):
            host[:] = self.payload
            return self

        def wait(self) -> None:
            pass

    class HbmLayer:
        def slice(self, offset: int, size: int) -> HbmSlice:
            assert (offset, size) == (4, 4)
            return HbmSlice(b"abcdefgh")

    class HostPage:
        @contextmanager
        def access(self):
            yield memoryview(b"abcdefgh")

    class HostPool:
        def buffer(self, page: int) -> HostPage:
            assert page == 2
            return HostPage()

    monkeypatch.setattr(offload.engine, "HostBuffer", HostBuffer)
    host = Host.__new__(Host)
    host.page_size = 2
    host.device_pool = SimpleNamespace(
        storage=SimpleNamespace(layers=[HbmLayer()]),
        pages=SimpleNamespace(pool=SimpleNamespace(bytes=4)),
    )
    host.storage_layout = SimpleNamespace(layer_ranges=[[(0, 8)]])
    host.group_layer_ids = ((0,),)
    host.engine_group_indices = (0,)
    host.host_cache = HostPool()
    transfers = [(2, [(0, 1)])]

    host._trace_device_page_payloads(
        transfers,
        direction="device_to_host",
        phase="source_before_copy",
        operation_id=7,
        request_label="trace-test",
    )
    host._trace_page_payloads(
        transfers,
        direction="device_to_host",
        phase="destination_after_copy",
        layer_id=None,
        operation_id=7,
        request_label="trace-test",
    )
    host._trace_page_payloads(
        transfers,
        direction="host_to_device",
        phase="source_before_copy",
        layer_id=0,
        operation_id=8,
        request_label="trace-test",
    )
    host._trace_device_page_payloads(
        transfers,
        direction="host_to_device",
        phase="destination_after_copy",
        operation_id=8,
        request_label="trace-test",
    )

    payloads = [fields for event, fields in events if event == "page.payload"]
    assert [payload["phase"] for payload in payloads] == [
        "source_before_copy",
        "destination_after_copy",
        "source_before_copy",
        "destination_after_copy",
    ]
    assert [payload["layer_id"] for payload in payloads] == [0, 0, 0, 0]
    assert {payload["checksum"] for payload in payloads} == {"8761f56eefb63c8c03768fbd206a9f39"}


def test_sglang_coalescing_option_must_be_boolean() -> None:
    from furiosa_opt_sglang.offload import _take_coalescing_option

    with pytest.raises(ValueError, match="coalescing must be a boolean"):
        _ = _take_coalescing_option({"coalescing": "yes"})


@pytest.mark.parametrize(
    ("slots", "reason"),
    [
        (range(16, 24), "hierarchical cache transfers move whole pages"),
        (range(8, 24), "a hierarchical cache page is a page's consecutive token slots"),
        ([*range(16, 31), 33], "a hierarchical cache page is a page's consecutive token slots"),
    ],
    ids=["partial", "unaligned", "gap"],
)
def test_hierarchical_cache_refuses_partial_pages(slots: Sequence[int], reason: str) -> None:
    """Token slots that are not whole pages of consecutive slots name no pages."""
    import torch

    from furiosa_opt_sglang import offload

    with pytest.raises(ValueError, match=reason):
        _ = offload.pages(torch.tensor(list(slots), dtype=torch.int64), 16)


@pytest.mark.parametrize(
    ("shape", "floating"), [((16,), True), ((2, 8), False)], ids=["float", "two-dimensional"]
)
def test_hierarchical_cache_refuses_other_slot_tensors(
    shape: tuple[int, ...], floating: bool
) -> None:
    """Token slots in a tensor other than one row of integers name no pages, though their values
    fill a whole page."""
    import torch

    from furiosa_opt_sglang import offload

    dtype = torch.float32 if floating else torch.int64
    with pytest.raises(ValueError, match="by a 1-D integer tensor"):
        _ = offload.pages(torch.arange(16, 32, dtype=dtype).reshape(shape), 16)


def test_file_storage_round_trips_engine_host_page(tmp_path) -> None:
    import torch
    from sglang.srt.mem_cache.hicache_storage import (
        HiCacheStorageConfig,
        PoolName,
        PoolTransfer,
    )

    from furiosa_opt_sglang.offload import Host
    from furiosa_opt_sglang.storage import FuriosaHiCacheFile

    class HostBufferPool:
        buffer_bytes = 12

        def __init__(self) -> None:
            self.pages = [bytearray(self.buffer_bytes) for _ in range(2)]

        def buffer(self, index: int) -> object:
            class Buffer:
                def __init__(self, page: bytearray) -> None:
                    self.page = page

                def access(self) -> memoryview:
                    return memoryview(self.page)

            return Buffer(self.pages[index])

    host = Host.__new__(Host)
    host.page_size = 4
    host.page_num = 2
    host.dtype = torch.uint8
    host_cache = HostBufferPool()
    host.host_cache = host_cache
    expected = bytes(range(1, 13))
    host_cache.pages[1][:] = expected

    assert host.get_dummy_flat_data_page().numel() == 12
    page = host.get_data_page(4)
    assert page.tolist() == list(expected)
    config = HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=False,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="engine-cache-test",
        extra_config={"file_storage_path": str(tmp_path)},
    )
    storage = FuriosaHiCacheFile(config)
    storage.register_mem_host_pool_v2(host, PoolName.KV)
    transfer = PoolTransfer(
        name=PoolName.KV,
        host_indices=torch.tensor([4, 5, 6, 7]),
        keys=["page-key"],
    )
    try:
        assert storage.batch_set_v2([transfer]) == {PoolName.KV: [True]}
        host_cache.pages[1][:] = bytes(12)
        assert storage.batch_get_v2([transfer]) == {PoolName.KV: [True]}
        assert bytes(host_cache.pages[1]) == expected

        host_cache.pages[0][:] = expected
        storage.register_mem_pool_host(host)
        host_indices = torch.tensor([0, 1, 2, 3])
        assert storage.batch_set_v1(["page-key-v1"], host_indices) == [True]
        host_cache.pages[0][:] = bytes(12)
        assert storage.batch_get_v1(["page-key-v1"], host_indices) == [True]
        assert bytes(host_cache.pages[0]) == expected
    finally:
        storage.close()


def test_mamba_pool_copies_and_restores_slots() -> None:
    from array import array
    from collections.abc import Callable
    from typing import cast

    import torch
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.memory_pool import (
        HybridReqToTokenPool,
        NoOpMHATokenToKVPool,
    )
    from sglang.srt.sampling.sampling_params import SamplingParams

    from furiosa_opt_sglang.recurrent import Config

    config = Config(hidden_size=8, num_hidden_layers=2)
    pool = HybridReqToTokenPool(
        size=2,
        mamba_size=3,
        mamba_spec_state_size=2,
        max_context_len=32,
        device="cpu",
        enable_memory_saver=False,
        cache_params=config.mamba2_cache_params,
        mamba_layer_ids=[0, 1],
        enable_mamba_extra_buffer=False,
        enable_overlap_schedule=False,
    )
    requests = [Req(str(i), "", array("i", [1, 2]), SamplingParams()) for i in range(2)]
    rows = pool.alloc(requests)
    assert rows is not None
    slots = pool.get_mamba_indices(torch.tensor(rows))
    # PyTorch erases element types from integer tensor list conversion.
    integers = cast("Callable[[torch.Tensor], list[int]]", torch.Tensor.tolist)
    for req, slot in zip(requests, integers(slots), strict=True):
        assert req.kv.mamba_pool_idx is not None
        assert slot == int(req.kv.mamba_pool_idx)
    cache = pool.mamba_pool.mamba_cache
    assert cache.conv[0].shape == (2, 4, 16, 4)
    assert cache.temporal.shape == (2, 4, 16, 16)
    for layer in range(2):
        cache.conv[0][layer, slots[0]] = layer + 1
        cache.temporal[layer, slots[0]] = layer + 3
    # SGLang leaves its state snapshot API unannotated.
    save = cast(
        "Callable[[torch.Tensor], tuple[list[torch.Tensor], torch.Tensor]]",
        pool.mamba_pool.get_cpu_copy,
    )
    restore = cast(
        "Callable[[tuple[list[torch.Tensor], torch.Tensor], torch.Tensor], None]",
        pool.mamba_pool.load_cpu_copy,
    )
    snapshot = save(slots[:1])
    pool.mamba_pool.copy_from(slots[:1], slots[1:])
    pool.mamba_pool.clear_slots(slots[:1])
    assert not cache.conv[0][:, slots[0]].any()
    assert not cache.temporal[:, slots[0]].any()
    for layer in range(2):
        assert torch.all(cache.conv[0][layer, slots[1]] == layer + 1)
        assert torch.all(cache.temporal[layer, slots[1]] == layer + 3)
    restore(snapshot, slots[:1])
    torch.testing.assert_close(cache.conv[0][:, slots[0]], cache.conv[0][:, slots[1]])
    torch.testing.assert_close(cache.temporal[:, slots[0]], cache.temporal[:, slots[1]])
    for req in requests:
        pool.free_mamba_cache(req)
        pool.free(req)
    assert pool.available_size() == 2
    assert pool.mamba_allocator.available_size() == 3
    pool.clear()
    assert not pool.req_index_to_mamba_index_mapping.any()
    tokens = NoOpMHATokenToKVPool(32, 1, torch.bfloat16, 1, 8, 0, "cpu", enable_memory_saver=False)
    # SGLang leaves its token-pool snapshot API unannotated.
    copy = cast("Callable[..., list[torch.Tensor]]", tokens.get_cpu_copy)
    load = cast("Callable[..., None]", tokens.load_cpu_copy)
    assert copy(torch.tensor([1, 31]), mamba_indices=slots) == []
    load([], torch.tensor([1, 31]), mamba_indices=slots)
    assert tokens.get_kv_size_bytes() == (0, 0)
