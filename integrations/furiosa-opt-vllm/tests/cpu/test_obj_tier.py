"""Focused object-tier tests using page memory views and a fake NIXL agent."""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest
from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.tiering.base import TransferJob

from furiosa_opt_vllm.decoder.cache.offload import obj
from furiosa_opt_vllm.decoder.cache.offload.spec import _tier_config


class _Buffer:
    def __init__(self, data: bytes) -> None:
        self.data = bytearray(data)
        self.active = 0
        self.guard = RLock()

    @contextmanager
    def access(self):
        with self.guard:
            self.active += 1
            try:
                yield memoryview(self.data)
            finally:
                self.active -= 1

    @property
    def tensor(self):
        return memoryview(self.data)


class _HostPool:
    def __init__(self, pages: list[bytes]) -> None:
        self.buffers = [_Buffer(page) for page in pages]
        self.buffer_bytes = len(pages[0])
        self.guard = RLock()
        for buffer in self.buffers:
            buffer.guard = self.guard

    @contextmanager
    def storage_access(self):
        with self.guard:
            yield

    def __len__(self) -> int:
        return len(self.buffers)

    def buffer(self, index: int) -> _Buffer:
        return self.buffers[index]

    def regions(self) -> list[tuple[int, int]]:
        return [
            (
                ctypes.addressof(ctypes.c_ubyte.from_buffer(buffer.data)),
                len(buffer.data),
            )
            for buffer in self.buffers
        ]


class _Registration:
    def __init__(self, descriptors, memory_type: str) -> None:
        self.descriptors = list(descriptors)
        self.memory_type = memory_type

    def trim(self):
        return self.descriptors


class _Agent:
    def __init__(self, *_args) -> None:
        self.objects: dict[str, bytes] = {}
        self.dlists: dict[object, list[tuple]] = {}
        self.transfers: dict[object, tuple] = {}
        self.writes: list[list[str]] = []
        self.transfer_result = "PROC"
        self.check_state = "DONE"
        self.raise_after_transfer = False
        self.fail_deregister_size: int | None = None
        self.fail_register_size: int | None = None
        self.fail_release = False
        self.interrupt_registration = None
        self.fail_dlist_type = None
        self.fail_object_deregister = False
        self.fail_write_after = None

    def create_backend(self, *_args) -> None:
        pass

    def register_memory(self, descriptors, mem_type):
        if self.interrupt_registration == mem_type:
            self.interrupt_registration = None
            raise KeyboardInterrupt("injected setup interruption")
        if (
            self.fail_register_size is not None
            and mem_type == "DRAM"
            and descriptors
            and descriptors[0][1] == self.fail_register_size
        ):
            self.fail_register_size = None
            raise RuntimeError("injected memory registration failure")
        return _Registration(descriptors, mem_type)

    def deregister_memory(self, registration) -> None:
        if self.fail_object_deregister and registration.memory_type == "OBJ":
            raise RuntimeError("injected object registration cleanup failure")
        if (
            self.fail_deregister_size is not None
            and registration.memory_type == "DRAM"
            and registration.descriptors
            and registration.descriptors[0][1] == self.fail_deregister_size
        ):
            raise RuntimeError("injected registration cleanup failure")

    def prep_xfer_dlist(self, _agent_name, descriptors, *_args):
        handle = object()
        self.dlists[handle] = list(descriptors)
        return handle

    def release_dlist_handle(self, handle) -> None:
        descriptors = self.dlists[handle]
        object_list = bool(descriptors and len(descriptors[0]) == 4)
        metadata_list = bool(descriptors and descriptors[0][1] == obj._MANIFEST.size)
        if (
            self.fail_dlist_type == "object"
            and object_list
            or self.fail_dlist_type == "manifest"
            and metadata_list
        ):
            raise RuntimeError("injected descriptor cleanup failure")
        self.dlists.pop(handle, None)

    def query_memory(self, descriptors, *_args):
        return [self.objects.get(descriptor[3]) for descriptor in descriptors]

    def make_prepped_xfer(
        self, operation, local_handle, local_indices, object_handle, object_indices
    ):
        handle = object()
        self.transfers[handle] = (
            operation,
            self.dlists[local_handle],
            list(map(int, local_indices)),
            self.dlists[object_handle],
            list(map(int, object_indices)),
        )
        return handle

    def transfer(self, handle):
        if self.transfer_result == "ERR":
            return "ERR"
        operation, local, local_indices, objects, object_indices = self.transfers[handle]
        keys = []
        for index, (local_index, object_index) in enumerate(
            zip(local_indices, object_indices, strict=True)
        ):
            if operation == "WRITE" and self.fail_write_after == index:
                self.fail_write_after = None
                return "ERR"
            local_desc = local[local_index]
            object_desc = objects[object_index]
            address, size, _device = local_desc[:3]
            object_key = object_desc[3]
            keys.append(object_key)
            if operation == "WRITE":
                self.objects[object_key] = ctypes.string_at(address, size)
            else:
                payload = self.objects.get(object_key)
                if payload is None:
                    return "ERR"
                assert len(payload) == size
                ctypes.memmove(address, payload, size)
        if operation == "WRITE":
            self.writes.append(keys)
        if self.raise_after_transfer:
            self.raise_after_transfer = False
            raise RuntimeError("transfer submitted before wrapper error")
        return self.transfer_result

    def check_xfer_state(self, _handle):
        return self.check_state

    def get_xfer_telemetry(self, _handle):
        return SimpleNamespace(xferDuration=1000)

    def release_xfer_handle(self, handle):
        if self.fail_release:
            raise RuntimeError("injected transfer cleanup failure")
        self.transfers.pop(handle, None)


class _FileMapper:
    @classmethod
    def from_offloading_spec(cls, *_args, **_kwargs):
        return cls()

    def get_file_name(self, key: OffloadKey) -> str:
        return f"cache/{bytes(key).hex()}.bin"


class _StoreConfig:
    def __init__(self, **_kwargs) -> None:
        pass

    def to_nixl_params(self) -> dict[str, str]:
        return {"bucket": "test"}


def _job(job_id: int, key: OffloadKey) -> TransferJob:
    return TransferJob(
        job_id=job_id,
        keys=[key],
        chunk_ids=np.asarray([0], dtype=np.int32),
        is_promotion=False,
        req_context=ReqContext(req_id=f"request-{job_id}"),
    )


def _manager(monkeypatch, host, agent, fingerprint="test-layout"):
    monkeypatch.setattr(
        obj.host_pool,
        "get",
        lambda _engine_id: SimpleNamespace(cache=host, layout_fingerprint=fingerprint),
    )
    monkeypatch.setattr(obj, "nixl_agent", lambda *_args: agent)
    monkeypatch.setattr(obj, "nixl_agent_config", lambda **_kwargs: object())
    monkeypatch.setattr(obj, "ObjStoreConfig", _StoreConfig)
    monkeypatch.setattr(obj, "FileMapper", _FileMapper)
    spec = SimpleNamespace(
        blocks_per_chunk=2,
        num_chunks=len(host) // 2,
        config=SimpleNamespace(engine_id="engine"),
        kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
    )
    return obj.FuriosaObjectStoreTierManager(
        spec, SimpleNamespace(strides=(16, 1)), "obj", store_config={}
    )


def test_obj_fragments_publish_manifest_after_pages_then_round_trip(
    monkeypatch,
) -> None:
    host = _HostPool([b"page0001", b"page0002"])
    agent = _Agent()
    manager = _manager(monkeypatch, host, agent)
    key = OffloadKey(b"cache-key")
    manifest = manager._manifest_key(key)

    manager.submit_store(_job(1, key))
    assert all(buffer.active == 1 for buffer in host.buffers)
    assert manifest not in agent.objects
    assert len(agent.objects) == 2

    assert list(manager.get_finished_jobs()) == []
    assert manifest in agent.objects
    assert list(manager.get_finished_jobs())[0].success
    assert all(buffer.active == 0 for buffer in host.buffers)
    fragment_keys = [key for key in agent.objects if ".page-" in key]
    assert len(fragment_keys) == 2
    assert {agent.objects[key] for key in fragment_keys} == {b"page0001", b"page0002"}
    assert len(agent.writes[1]) == 1

    for buffer in host.buffers:
        buffer.data[:] = b"\0" * len(buffer.data)
    manager.submit_load(_job(2, key))
    assert all(buffer.active == 1 for buffer in host.buffers)
    assert list(manager.get_finished_jobs()) == []
    result = list(manager.get_finished_jobs())
    assert len(result) == 1 and result[0].success
    assert [bytes(buffer.data) for buffer in host.buffers] == [b"page0001", b"page0002"]
    assert all(buffer.active == 0 for buffer in host.buffers)

    invalidated = []
    mark_miss = manager._lookup_manager.mark_miss

    def record_miss(keys):
        invalidated.extend(keys)
        mark_miss(keys)

    monkeypatch.setattr(manager._lookup_manager, "mark_miss", record_miss)
    del agent.objects[fragment_keys[0]]
    manager.submit_load(_job(3, key))
    failed = list(manager.get_finished_jobs())
    assert len(failed) == 1 and not failed[0].success
    assert invalidated == [key]
    assert all(buffer.active == 0 for buffer in host.buffers)
    assert not manager._transfers
    manager.shutdown()


def test_obj_fragment_transfer_error_fails_without_manifest_and_releases_pages(
    monkeypatch,
) -> None:
    host = _HostPool([b"page0001", b"page0002"])
    agent = _Agent()
    agent.transfer_result = "ERR"
    manager = _manager(monkeypatch, host, agent)
    key = OffloadKey(b"failed-cache-key")
    manifest = manager._manifest_key(key)

    manager.submit_store(_job(3, key))

    result = list(manager.get_finished_jobs())
    assert len(result) == 1 and not result[0].success
    assert manifest not in agent.objects
    assert all(buffer.active == 0 for buffer in host.buffers)
    assert not agent.transfers
    manager.shutdown()


def test_obj_transfer_exception_retains_page_leases_until_completion(monkeypatch) -> None:
    host = _HostPool([b"page0001", b"page0002"])
    agent = _Agent()
    agent.check_state = "PROC"
    agent.raise_after_transfer = True
    manager = _manager(monkeypatch, host, agent)
    key = OffloadKey(b"uncertain-cache-key")
    manifest = manager._manifest_key(key)

    manager.submit_store(_job(4, key))
    assert all(buffer.active == 1 for buffer in host.buffers)
    assert manifest not in agent.objects
    assert list(manager.get_finished_jobs()) == []
    assert all(buffer.active == 1 for buffer in host.buffers)

    agent.check_state = "DONE"
    assert list(manager.get_finished_jobs()) == []
    assert all(buffer.active == 1 for buffer in host.buffers)
    assert manifest in agent.objects
    assert list(manager.get_finished_jobs())[0].success
    assert all(buffer.active == 0 for buffer in host.buffers)
    manager.shutdown()


def test_obj_manifest_memory_is_quarantined_if_deregister_fails(monkeypatch) -> None:
    host = _HostPool([b"page0001", b"page0002"])
    agent = _Agent()
    manager = _manager(monkeypatch, host, agent)
    key = OffloadKey(b"cleanup-cache-key")
    before = len(obj._QUARANTINED_NIXL_RESOURCES)
    agent.fail_deregister_size = obj._MANIFEST.size

    manager.submit_store(_job(5, key))
    assert list(manager.get_finished_jobs()) == []
    result = list(manager.get_finished_jobs())

    assert len(result) == 1 and result[0].success
    quarantined = obj._QUARANTINED_NIXL_RESOURCES[before:]
    assert any(
        any(isinstance(resource, bytearray) for resource in entry)
        and any(
            isinstance(resource, _Registration) and resource.memory_type == "DRAM"
            for resource in entry
        )
        for entry in quarantined
    )
    assert all(buffer.active == 0 for buffer in host.buffers)
    agent.fail_deregister_size = None
    with pytest.raises(ExceptionGroup, match="terminal cleanup") as error:
        manager.shutdown()
    assert any("registration cleanup failure" in str(item) for item in error.value.exceptions)


def test_obj_manifest_start_failure_completes_job_and_quarantines_memory(monkeypatch) -> None:
    host = _HostPool([b"page0001", b"page0002"])
    agent = _Agent()
    manager = _manager(monkeypatch, host, agent)
    key = OffloadKey(b"phase-start-failure-key")
    manifest = manager._manifest_key(key)
    before = len(obj._QUARANTINED_NIXL_RESOURCES)
    agent.fail_register_size = obj._MANIFEST.size

    manager.submit_store(_job(6, key))
    result = list(manager.get_finished_jobs())

    assert len(result) == 1 and not result[0].success
    assert manifest not in agent.objects
    assert not manager._transfers
    assert all(buffer.active == 0 for buffer in host.buffers)
    quarantined = obj._QUARANTINED_NIXL_RESOURCES[before:]
    assert any(any(isinstance(resource, bytearray) for resource in entry) for entry in quarantined)
    manager.shutdown()


@pytest.mark.parametrize(
    ("tier_type", "reason"),
    [
        ("p2p", "one contiguous primary span"),
        ("kvcr", "one contiguous FrameworkDramInput"),
    ],
)
def test_unsupported_contiguous_tiers_fail_with_layout_reason(tier_type: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        _tier_config({"type": tier_type}, {})


def test_obj_schedule_hook_releases_exports_before_same_thread_device_submission(monkeypatch):
    from vllm.v1.kv_offload.base import ScheduleEndContext
    from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

    from furiosa_opt_models.cache_transfer import PageCopies

    host = _HostPool([b"page0001", b"page0002", bytes(8), bytes(8)])
    agent = _Agent()
    manager = _manager(monkeypatch, host, agent)
    manager.submit_store(_job(1, OffloadKey(b"first")))
    assert list(manager.get_finished_jobs()) == []  # Starts the manifest phase.
    assert [buffer.active for buffer in host.buffers] == [1, 1, 0, 0]

    class Device:
        placement = SimpleNamespace(chips=[0])
        submitted = 0

        def to_host(self, pairs):
            if any(buffer.active for buffer in host.buffers):
                raise BufferError("native allocation has exported pages")
            for source, target in pairs:
                assert len(source) == len(target) == 8
                target[:] = source
            self.submitted += 1
            return SimpleNamespace(done=lambda: True, wait=lambda: None)

    class Layer:
        def __init__(self):
            self.data = bytearray(32)
            self.data[16:24] = b"device02"

        def __getitem__(self, entries):
            return memoryview(self.data)[entries.start * 8 : entries.stop * 8]

    device = Device()
    cache = SimpleNamespace(
        spec=SimpleNamespace(layers=[0], entry_bytes=8),
        count=4,
        layers=[Layer()],
    )
    copies = PageCopies([cache], device)
    with pytest.raises(BufferError, match="exported pages"):
        copies.copy_out([(2, [(0, 2)])], host)
    order = []

    def cascade():
        order.append("cascades")
        manager.submit_store(_job(2, OffloadKey(b"second")))

    def flush_lookup():
        assert len(manager._transfers) == 2
        order.append("lookup")

    policy = TieringOffloadingManager.__new__(TieringOffloadingManager)
    policy.secondary_tiers = [manager]
    policy._tier_parents = {manager: None}
    policy._maybe_process_finished_jobs = lambda: order.append("poll")
    policy._flush_pending_promotions = lambda: order.append("promotions")
    policy._flush_pending_cascades = cascade
    monkeypatch.setattr(
        manager, "serve_external_requests", lambda _parent: order.append("external")
    )
    monkeypatch.setattr(manager._lookup_manager, "flush", flush_lookup)
    policy.on_schedule_end(ScheduleEndContext(new_req_ids=(), preempted_req_ids=()))
    assert order == ["poll", "external", "promotions", "cascades", "lookup"]
    assert all(buffer.active == 0 for buffer in host.buffers)
    copies.copy_out([(2, [(0, 2)])], host).wait()
    assert device.submitted == 1
    assert bytes(host.buffers[2].data) == b"device02"
    results = list(manager.get_finished_jobs())
    assert len(results) == 2 and all(result.success for result in results)
    copies.shutdown()
    manager.shutdown()


def test_obj_terminal_release_failure_finishes_and_preserves_cleanup_error(monkeypatch):
    host = _HostPool([b"page0001", b"page0002"])
    agent = _Agent()
    manager = _manager(monkeypatch, host, agent)
    manager.submit_store(_job(1, OffloadKey(b"cleanup")))
    agent.fail_release = True
    host_handle = manager._dram_prepped_handle
    before = len(obj._QUARANTINED_NIXL_RESOURCES)
    manager.drain_jobs()
    result = list(manager.get_finished_jobs())
    assert len(result) == 1 and not result[0].success
    assert not manager._transfers
    assert all(buffer.active == 0 for buffer in host.buffers)
    assert len(obj._QUARANTINED_NIXL_RESOURCES) == before + 1
    with pytest.raises(ExceptionGroup, match="terminal cleanup") as error:
        manager.shutdown()
    assert str(error.value.exceptions[0]) == "injected transfer cleanup failure"
    assert host_handle in agent.dlists


def test_obj_equal_size_layouts_cannot_read_each_others_fragments(monkeypatch):
    host = _HostPool([b"page0001", b"page0002"])
    agent = _Agent()
    first = _manager(monkeypatch, host, agent, fingerprint="layers-0-1")
    key = OffloadKey(b"same-model-and-block")
    first.submit_store(_job(1, key))
    first.drain_jobs()
    second = _manager(monkeypatch, host, agent, fingerprint="layers-1-0")
    assert first._manifest_key(key) != second._manifest_key(key)
    assert list(second._lookup_manager.batch_lookup([key], ReqContext(req_id="lookup"))) == [False]
    first.shutdown()
    second.shutdown()


@pytest.mark.parametrize(
    "operation,stage", [("store", "initial"), ("load", "initial"), ("store", "next")]
)
def test_obj_setup_baseexception_completes_phase_less_jobs_once(operation, stage, monkeypatch):
    host = _HostPool([b"page0001", b"page0002"])
    agent = _Agent()
    manager = _manager(monkeypatch, host, agent)
    key = OffloadKey(b"interrupted")
    if stage == "next":
        manager.submit_store(_job(8, key))
        agent.interrupt_registration = "DRAM"
        with pytest.raises(KeyboardInterrupt, match="setup interruption"):
            list(manager.get_finished_jobs())
    else:
        agent.interrupt_registration = "OBJ" if operation == "store" else "DRAM"
        with pytest.raises(KeyboardInterrupt, match="setup interruption"):
            getattr(manager, f"submit_{operation}")(_job(8, key))
    assert manager._transfers == {}
    result = list(manager.get_finished_jobs())
    assert [(item.job_id, item.success) for item in result] == [(8, False)]
    assert all(page.active == 0 for page in host.buffers)
    assert list(manager.get_finished_jobs()) == []
    manager.shutdown()


@pytest.mark.parametrize("cleanup", ["object-dlist", "object-registration", "manifest-dlist"])
def test_obj_every_terminal_cleanup_failure_is_surfaced_and_quarantined(cleanup, monkeypatch):
    host = _HostPool([b"page0001", b"page0002"])
    agent = _Agent()
    manager = _manager(monkeypatch, host, agent)
    before = len(obj._QUARANTINED_NIXL_RESOURCES)
    manager.submit_store(_job(9, OffloadKey(b"cleanup-each-stage")))
    if cleanup == "manifest-dlist":
        assert list(manager.get_finished_jobs()) == []
        agent.fail_dlist_type = "manifest"
    elif cleanup == "object-dlist":
        agent.fail_dlist_type = "object"
    else:
        agent.fail_object_deregister = True
    result = []
    for _ in range(3):
        result.extend(manager.get_finished_jobs())
    assert len(result) == 1
    assert all(page.active == 0 for page in host.buffers)
    assert len(obj._QUARANTINED_NIXL_RESOURCES) > before
    with pytest.raises(ExceptionGroup, match="terminal cleanup") as error:
        manager.shutdown()
    assert any("cleanup failure" in str(item) for item in error.value.exceptions)


def test_failed_obj_overwrite_preserves_previous_manifest_and_generation(monkeypatch):
    host = _HostPool([b"page0001", b"page0002"])
    agent = _Agent()
    manager = _manager(monkeypatch, host, agent)
    key = OffloadKey(b"overwrite")
    manager.submit_store(_job(10, key))
    assert list(manager.get_finished_jobs()) == []
    assert list(manager.get_finished_jobs())[0].success
    previous = dict(agent.objects)
    manifest = manager._manifest_key(key)
    host.buffers[0].data[:] = b"changed1"
    host.buffers[1].data[:] = b"changed2"
    agent.fail_write_after = 1
    manager.submit_store(_job(11, key))
    assert not list(manager.get_finished_jobs())[0].success
    assert agent.objects[manifest] == previous[manifest]
    assert all(agent.objects[name] == payload for name, payload in previous.items())
    assert len(agent.objects) == len(previous) + 1  # A failed fresh generation may leave an orphan.
    host.buffers[0].data[:] = b"00000000"
    host.buffers[1].data[:] = b"00000000"
    manager.submit_load(_job(12, key))
    assert list(manager.get_finished_jobs()) == []
    assert list(manager.get_finished_jobs())[0].success
    assert [bytes(page.data) for page in host.buffers] == [b"page0001", b"page0002"]
    manager.shutdown()
