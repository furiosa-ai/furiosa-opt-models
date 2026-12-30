"""Focused object-tier tests using page memory views and a fake NIXL agent."""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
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

    @contextmanager
    def access(self):
        self.active += 1
        try:
            yield memoryview(self.data)
        finally:
            self.active -= 1


class _HostPool:
    def __init__(self, pages: list[bytes]) -> None:
        self.buffers = [_Buffer(page) for page in pages]
        self.buffer_bytes = len(pages[0])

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

    def create_backend(self, *_args) -> None:
        pass

    def register_memory(self, descriptors, mem_type):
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
        for local_index, object_index in zip(local_indices, object_indices, strict=True):
            local_desc = local[local_index]
            object_desc = objects[object_index]
            address, size, _device = local_desc[:3]
            object_key = object_desc[3]
            keys.append(object_key)
            if operation == "WRITE":
                self.objects[object_key] = ctypes.string_at(address, size)
            else:
                payload = self.objects[object_key]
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


def test_obj_fragments_publish_manifest_after_pages_then_round_trip(
    monkeypatch,
) -> None:
    host = _HostPool([b"page0001", b"page0002"])
    agent = _Agent()
    monkeypatch.setattr(obj.host_pool, "get", lambda _engine_id: SimpleNamespace(cache=host))
    monkeypatch.setattr(obj, "nixl_agent", lambda *_args: agent)
    monkeypatch.setattr(obj, "nixl_agent_config", lambda **_kwargs: object())
    monkeypatch.setattr(obj, "ObjStoreConfig", _StoreConfig)
    monkeypatch.setattr(obj, "FileMapper", _FileMapper)
    spec = SimpleNamespace(
        blocks_per_chunk=2,
        num_chunks=1,
        config=SimpleNamespace(engine_id="engine"),
        kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
    )
    manager = obj.FuriosaObjectStoreTierManager(
        spec,
        SimpleNamespace(strides=(16, 1)),
        "obj",
        store_config={},
    )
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
    manager.shutdown()


def test_obj_fragment_transfer_error_fails_without_manifest_and_releases_pages(
    monkeypatch,
) -> None:
    host = _HostPool([b"page0001", b"page0002"])
    agent = _Agent()
    agent.transfer_result = "ERR"
    monkeypatch.setattr(obj.host_pool, "get", lambda _engine_id: SimpleNamespace(cache=host))
    monkeypatch.setattr(obj, "nixl_agent", lambda *_args: agent)
    monkeypatch.setattr(obj, "nixl_agent_config", lambda **_kwargs: object())
    monkeypatch.setattr(obj, "ObjStoreConfig", _StoreConfig)
    monkeypatch.setattr(obj, "FileMapper", _FileMapper)
    spec = SimpleNamespace(
        blocks_per_chunk=2,
        num_chunks=1,
        config=SimpleNamespace(engine_id="engine"),
        kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
    )
    manager = obj.FuriosaObjectStoreTierManager(
        spec,
        SimpleNamespace(strides=(16, 1)),
        "obj",
        store_config={},
    )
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
    monkeypatch.setattr(obj.host_pool, "get", lambda _engine_id: SimpleNamespace(cache=host))
    monkeypatch.setattr(obj, "nixl_agent", lambda *_args: agent)
    monkeypatch.setattr(obj, "nixl_agent_config", lambda **_kwargs: object())
    monkeypatch.setattr(obj, "ObjStoreConfig", _StoreConfig)
    monkeypatch.setattr(obj, "FileMapper", _FileMapper)
    spec = SimpleNamespace(
        blocks_per_chunk=2,
        num_chunks=1,
        config=SimpleNamespace(engine_id="engine"),
        kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
    )
    manager = obj.FuriosaObjectStoreTierManager(
        spec,
        SimpleNamespace(strides=(16, 1)),
        "obj",
        store_config={},
    )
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
    monkeypatch.setattr(obj.host_pool, "get", lambda _engine_id: SimpleNamespace(cache=host))
    monkeypatch.setattr(obj, "nixl_agent", lambda *_args: agent)
    monkeypatch.setattr(obj, "nixl_agent_config", lambda **_kwargs: object())
    monkeypatch.setattr(obj, "ObjStoreConfig", _StoreConfig)
    monkeypatch.setattr(obj, "FileMapper", _FileMapper)
    spec = SimpleNamespace(
        blocks_per_chunk=2,
        num_chunks=1,
        config=SimpleNamespace(engine_id="engine"),
        kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
    )
    manager = obj.FuriosaObjectStoreTierManager(
        spec,
        SimpleNamespace(strides=(16, 1)),
        "obj",
        store_config={},
    )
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
    manager.shutdown()


def test_obj_manifest_start_failure_completes_job_and_quarantines_memory(monkeypatch) -> None:
    host = _HostPool([b"page0001", b"page0002"])
    agent = _Agent()
    monkeypatch.setattr(obj.host_pool, "get", lambda _engine_id: SimpleNamespace(cache=host))
    monkeypatch.setattr(obj, "nixl_agent", lambda *_args: agent)
    monkeypatch.setattr(obj, "nixl_agent_config", lambda **_kwargs: object())
    monkeypatch.setattr(obj, "ObjStoreConfig", _StoreConfig)
    monkeypatch.setattr(obj, "FileMapper", _FileMapper)
    spec = SimpleNamespace(
        blocks_per_chunk=2,
        num_chunks=1,
        config=SimpleNamespace(engine_id="engine"),
        kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
    )
    manager = obj.FuriosaObjectStoreTierManager(
        spec,
        SimpleNamespace(strides=(16, 1)),
        "obj",
        store_config={},
    )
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
