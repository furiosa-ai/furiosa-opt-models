"""KV offloading transfer job accounting runs without a device."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import cast, final

import numpy as np
import pytest
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LookupResult,
    OffloadingSpec,
    OffloadKey,
    ReqContext,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.tiering.base import TransferJob

import furiosa_opt_models as engine
from furiosa_opt_vllm.decoder.cache import offload


@final
class FakeCopy:
    """A stand-in for `offload.Copy` whose completion or failure is controlled by the test."""

    def __init__(self, failure: OSError | None = None) -> None:
        self.ended = False
        self.waited = False
        self.failure = failure

    def done(self, wait: bool = False) -> bool:
        if wait:
            self.waited = True
            self.ended = True
        if self.failure is not None:
            raise self.failure
        return self.ended


@final
class FakeHost:
    """A minimal host tier returning pre-seeded `FakeCopy` instances for `offload.Handler`."""

    block = 64

    def __init__(self, copies: list[FakeCopy]) -> None:
        self._copies = iter(copies)
        self.submitted: list[tuple[bool, offload.Pairs]] = []

    def transfer(self, pairs: offload.Pairs, store: bool) -> FakeCopy:
        self.submitted.append((store, pairs))
        return next(self._copies)


def _specs(block: int, slot: int) -> tuple[GPULoadStoreSpec, CPULoadStoreSpec]:
    gpu = GPULoadStoreSpec(
        block_ids=[block],
        group_sizes=[1],
        block_indices=[0],
    )
    cpu = CPULoadStoreSpec([slot])
    return gpu, cpu


def _handler(*copies: FakeCopy) -> offload.Handler:
    handler = offload.Handler(FakeHost(list(copies)), groups=1, blocks_per_chunk=1)
    for job_id in range(len(copies)):
        gpu, cpu = _specs(job_id, job_id)
        assert handler.submit_store(job_id, gpu, cpu)
        handler.flush()
    handler.stores.started()
    return handler


def test_reports_each_job_once_it_ends() -> None:
    """A poll skips running jobs and reports each finished job once in completion order."""
    first, second = FakeCopy(), FakeCopy()
    handler = _handler(first, second)
    try:
        assert handler.get_finished() == []
        second.ended = True
        assert [result.job_id for result in handler.get_finished()] == [1]
        assert handler.get_finished() == []
        first.ended = True
        (result,) = handler.get_finished()
        assert (result.job_id, result.success, result.transfer_size) == (0, True, 64)
        assert handler.get_finished() == []
    finally:
        handler.shutdown()


def test_waits_only_for_named_jobs() -> None:
    """A wait ends the named jobs alone and leaves their reports to the next poll."""
    first, second = FakeCopy(), FakeCopy()
    handler = _handler(first, second)
    try:
        handler.wait({0, 7})
        assert (first.waited, second.waited) == (True, False)
        assert [result.job_id for result in handler.get_finished()] == [0]
    finally:
        first.ended = second.ended = True
        handler.shutdown()


def test_reports_failed_copy_as_unsuccessful() -> None:
    """An OSError from a copy marks the job failed instead of crashing the poll."""
    first, second = FakeCopy(), FakeCopy(OSError("copy failed"))
    handler = _handler(first, second)
    try:
        results = handler.get_finished()
        assert [(r.job_id, r.success) for r in results] == [(1, False)]
    finally:
        first.ended = True
        handler.shutdown()


def test_wait_retains_failure_for_poll() -> None:
    """Waiting on a failed job does not raise; the next poll reports `success=False`."""
    failing = FakeCopy(OSError("io error"))
    handler = _handler(failing)
    try:
        handler.wait({0})
        assert failing.waited
        assert [(r.job_id, r.success) for r in handler.get_finished()] == [(0, False)]
    finally:
        handler.shutdown()


def test_flush_submits_stores_before_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    """`Handler.flush()` submits held stores before held loads when flushing both."""
    store_copy, load_copy = FakeCopy(), FakeCopy()
    host = FakeHost([store_copy, load_copy])
    handler = offload.Handler(host, groups=1, blocks_per_chunk=1)
    try:
        gpu0, cpu0 = _specs(0, 0)
        gpu1, cpu1 = _specs(1, 1)
        assert handler.submit_load(0, cpu0, gpu0)
        assert handler.submit_store(1, gpu1, cpu1)
        order: list[bool] = []
        orig_store = handler.stores.submit
        orig_load = handler.loads.submit

        def rec_store(pairs: offload.Pairs) -> offload.Deferred:
            order.append(True)
            return orig_store(pairs)

        def rec_load(pairs: offload.Pairs) -> offload.Deferred:
            order.append(False)
            return orig_load(pairs)

        monkeypatch.setattr(handler.stores, "submit", rec_store)
        monkeypatch.setattr(handler.loads, "submit", rec_load)
        handler.flush()
        assert order == [True, False]
    finally:
        store_copy.ended = load_copy.ended = True
        handler.shutdown()


def test_writes_eight_files_at_once() -> None:
    """A burst of stores moves eight files together: each waits for the seven others."""
    together, moved = threading.Barrier(8), threading.Semaphore(0)

    def move() -> None:
        _ = together.wait(timeout=10)
        moved.release()

    part = SimpleNamespace(store=True, kept=None, move=move)
    offload.Files().submit(cast("list[offload.Part]", cast("object", [part] * 8)))
    assert all(moved.acquire(timeout=10) for _ in range(8))


@pytest.mark.parametrize(("owns", "deleters"), [(True, 2), (False, 1)])
def test_removes_a_shared_tiers_files_beside_each_other(
    owns: bool, deleters: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner of a shared tier removes two evicted files at once; another instance, one."""
    together, removed = threading.Barrier(deleters), threading.Semaphore(0)

    def remove(*_file: object) -> None:
        _ = together.wait(timeout=10)
        removed.release()

    monkeypatch.setattr(offload.Directory, "remove", remove)
    tier = offload.Disk(
        cast("OffloadingSpec", cast("object", None)),
        cast("offload.HostCache", cast("object", None)),
        lambda key: False,
        root_dir=str(tmp_path),
        max_bytes=1 << 20,
        shared=True,
        owns=owns,
    )
    try:
        assert tier.files is not None
        for name in range(deleters):
            tier.files.discard(OffloadKey(bytes([name])), None, None)
        assert all(removed.acquire(timeout=10) for _ in range(deleters))
    finally:
        tier.shutdown()


@final
class Slot(bytearray):  # pyright: ignore[reportUninitializedInstanceVariable]
    """A host slot, as the engine's file copies take one."""

    @property
    def nbytes(self) -> int:
        return len(self)

    def read_from_file(self, path: str, _offset: int, _size: int) -> None:
        self[:] = Path(path).read_bytes()

    def write_to_file(self, path: str) -> None:
        _ = Path(path).write_bytes(self)


@final
class Slots:
    """Host slots of 4 bytes, whose file copies end before `files` returns."""

    block = 4

    def __init__(self) -> None:
        self.held = [Slot(4) for _ in range(8)]

    def files(
        self, slots: list[int], paths: list[str], store: bool, names: list[str] | None = None
    ) -> list[offload.Part]:
        parts = [
            offload.Part(
                cast("engine.Tensor[engine.host.Dram]", cast("object", self.held[slot])),
                path,
                store=store,
                name=name,
            )
            for slot, path, name in zip(slots, paths, names or paths, strict=True)
        ]
        for part in parts:
            part.move()
        return parts


def _moved(tier: offload.Disk, *, store: bool, key: OffloadKey, slot: int) -> bool:
    """Runs one job of `key` between `slot` and its file; whether it succeeded."""
    context = ReqContext("request", None)
    job = TransferJob(1, [key], np.array([slot]), not store, context)
    (tier.submit_store if store else tier.submit_load)(job)
    (result,) = tier.get_finished_jobs()
    return result.success


def _until(done: Callable[[], bool]) -> None:
    for _ in range(500):
        if done():
            return
        time.sleep(0.01)
    pytest.fail("the tier's threads never caught up")


def test_hands_a_shared_file_to_the_tiers_owner(tmp_path: Path) -> None:
    """The owner of a shared tier takes each file another instance writes into its own capacity: the
    writer's eviction leaves it readable, and the owner's removes it for both."""
    owner_slots, slots = Slots(), Slots()

    def start(host: Slots, *, owns: bool, chunks: int) -> offload.Disk:
        return offload.Disk(
            cast("OffloadingSpec", cast("object", None)),
            cast("offload.HostCache", cast("object", host)),
            lambda key: False,
            root_dir=str(tmp_path),
            max_bytes=4 * chunks,
            shared=True,
            owns=owns,
        )

    owner, writer = start(owner_slots, owns=True, chunks=2), start(slots, owns=False, chunks=1)
    first, second, third, fourth = (make_offload_key(bytes([name]) * 4, 0) for name in range(1, 5))
    context = ReqContext("request", None)
    try:
        slots.held[0][:] = b"abcd"
        assert _moved(writer, store=True, key=first, slot=0)
        _until(lambda: (owner.landed(), first in owner.own)[1])
        # The writer's one chunk makes room for the next, and the owner keeps its file.
        assert _moved(writer, store=True, key=second, slot=1)
        assert list(writer.own) == [second]
        assert _moved(owner, store=False, key=first, slot=5) and owner_slots.held[5] == b"abcd"
        _until(lambda: (owner.landed(), second in owner.own)[1])
        # The owner's two chunks make room for two more, and the removed ones miss everywhere.
        for key in (third, fourth):
            assert _moved(owner, store=True, key=key, slot=2)
        assert list(owner.own) == [third, fourth]
        for key in (first, second):
            _until(lambda key=key: writer.lookup(key, context) is LookupResult.MISS)
        assert writer.lookup(third, context) is LookupResult.HIT
    finally:
        writer.shutdown()
        owner.shutdown()


def test_versions_aligned_partial_record_keys() -> None:
    """An aligned sliding-window group is versioned in a partial record, so version 0 and version 1
    produce distinct offload keys for it while leaving full-attention groups unchanged."""
    import torch
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, ManagerConfig

    from furiosa_opt_vllm.decoder.cache.manager import window_config
    from furiosa_opt_vllm.decoder.cache.offload import Partial

    full = KVCacheGroup(
        kv_cache_specs={
            "caches.0.0": AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=torch.bfloat16
            )
        },
        block_size=16,
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
    )
    aligned = KVCacheGroup(
        kv_cache_specs={
            "caches.0.1": AttentionSpec(
                block_size=64, num_kv_heads=1, head_size=1, dtype=torch.bfloat16
            )
        },
        block_size=64,
        manager_config=window_config(64, aligned=True),
    )
    partial = Partial.of(80, [full, aligned], hashed=16, aligned=64, end=True)
    assert partial is not None
    assert partial.versioned == (1,)
    hashes = [bytes([i]) * 8 for i in range(8)]
    v0 = partial.places(hashes, version=0)
    v1 = partial.places(hashes, version=1)
    assert v0[0] == v1[0]
    assert v0[1] != v1[1]


def test_riders_record_and_flush_pending_push_work(served: Path) -> None:
    """An aligned rider group outside vLLM's offloaded groups still allows partial records, rides on
    its host slot in transfer jobs, and keeps `has_pending_push_work` true until flushed."""
    import torch
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        build_offloading_config,
    )
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheConfig,
        KVCacheGroup,
        ManagerConfig,
    )

    from furiosa_opt_vllm.decoder.cache.manager import window_config
    from furiosa_opt_vllm.decoder.cache.offload import (
        Partial,
        Ridden,
        Scheduler,
        Spec,
    )
    from furiosa_opt_vllm.decoder.config.offloading import CONNECTOR, CONNECTOR_MODULE

    full = KVCacheGroup(
        kv_cache_specs={
            "caches.0.0": AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=1, dtype=torch.bfloat16
            )
        },
        block_size=16,
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
    )
    aligned = KVCacheGroup(
        kv_cache_specs={
            "caches.0.1": AttentionSpec(
                block_size=64, num_kv_heads=1, head_size=1, dtype=torch.bfloat16
            )
        },
        block_size=64,
        manager_config=window_config(64, aligned=True),
    )
    partial = Partial.of(80, [full, aligned], hashed=16, aligned=64, end=True)
    assert partial is not None
    hashes = [bytes([i]) * 8 for i in range(8)]
    placed = partial.places(hashes, offloaded=[0], host=0, version=1)
    assert len(placed) == 1
    assert [owner for _, owner, _ in placed[0]] == [0, 1]

    vllm_config = EngineArgs(
        model=str(served),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        kv_transfer_config=KVTransferConfig(
            kv_connector=CONNECTOR,
            kv_connector_module_path=CONNECTOR_MODULE,
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": 1 << 20,
                "partial_store": True,
                "partial_load": True,
            },
        ),
    ).create_engine_config()
    kv_config = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[],
        kv_cache_groups=[full, aligned],
    )
    spec = Spec(build_offloading_config(vllm_config, kv_config))
    sched = Scheduler(spec, vllm_config, kv_config)
    assert sched.offloaded == [0]
    assert sched.partial_store and sched.partial_load and sched.records is not None
    assert not sched.has_pending_push_work()
    sched.records.completed["req-1"] = (partial, [[(1, 4)], [(2, 1)]])
    assert sched.has_pending_push_work()

    copy = FakeCopy()
    copy.ended = True
    host = FakeHost([copy])
    handler = offload.Handler(host, groups=1, blocks_per_chunk=1, group_index={0: 0, 1: 1})
    ridden = Ridden([10, 20], group_sizes=[2], block_indices=[0], owners=[0, 1])
    assert handler.submit_load(1, CPULoadStoreSpec([3, 4]), ridden)
    handler.flush()
    handler.wait({1})
    assert host.submitted == [(False, [[(10, 3)], [(20, 4)]])]


def test_splits_a_load_into_batches_of_its_target_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    """A load goes to the device in batches that each reach the target count of driver pieces."""
    batches: list[int] = []

    @final
    class Device:
        def to_device(self, pairs: list[object], *, bulk: bool = False) -> object:
            assert bulk
            batches.append(len(pairs))
            return SimpleNamespace(done=lambda: True)

    size = offload.ESTIMATED_PIECE_BYTES
    monkeypatch.setattr(offload, "PACK_TARGET_PIECES", 2)
    # Two slots an allocation.
    monkeypatch.setattr(offload, "ARENA", 2 * size)
    pages = cast("engine.decoder.cache.Pages", cast("object", range(size)))
    device = cast("engine.Device", cast("object", Device()))
    host = offload.HostCache([pages], device, slots=6, factor=1, block=size)
    _ = host.transfer([[(1, 0), (2, 1), (3, 2), (4, 3), (5, 4)]], store=False)
    assert batches == [2, 2, 1]


@pytest.mark.parametrize("error", [RuntimeError, BufferError, ValueError])
def test_waits_for_submitted_batches_when_one_is_refused(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    """A refused batch raises its own error once the batches of the load before it ended."""
    waits: list[int] = []

    @final
    class Device:
        def __init__(self) -> None:
            self.batches = 0

        def to_device(self, _pairs: list[object], *, bulk: bool = False) -> object:
            assert bulk
            self.batches += 1
            if self.batches == 3:
                raise error("refused")
            return SimpleNamespace(wait=lambda batch=self.batches: waits.append(batch))

    size = offload.ESTIMATED_PIECE_BYTES
    monkeypatch.setattr(offload, "PACK_TARGET_PIECES", 1)
    monkeypatch.setattr(offload, "ARENA", size)
    pages = cast("engine.decoder.cache.Pages", cast("object", range(size)))
    device = cast("engine.Device", cast("object", Device()))
    host = offload.HostCache([pages], device, slots=4, factor=1, block=size)
    with pytest.raises(error, match="refused"):
        _ = host.transfer([[(1, 0), (2, 1), (3, 2), (4, 3)]], store=False)
    assert waits == [1, 2]


@pytest.mark.parametrize("error", [RuntimeError, BufferError])
def test_fails_a_file_copy_whose_memory_is_refused(error: type[Exception]) -> None:
    """A file copy that the slot's memory refuses ends as a failure, never as a stored file."""

    def refuse(*_: object) -> None:
        raise error("refused")

    slot = SimpleNamespace(write_to_file=refuse)
    part = offload.Part(
        cast("engine.Tensor[engine.host.Dram]", cast("object", slot)), "unwritten", store=True
    )
    part.move()
    assert part.ended.is_set() and part.kept is None
    assert isinstance(part.failure, OSError) and str(part.failure) == "refused"


def test_state_incremental_offload_keys_and_settle_max_tokens() -> None:
    """`State.update_offload_keys` matches stock keying incrementally and `settle` honors caps."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.events import (
        OffloadingEventGroupSpec,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
        GroupOffloadConfig,
        RequestOffloadState,
        SchedulerOffloadConfig,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.on_compute import (
        OnComputeStoreHandler,
    )
    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import ManagerConfig
    from vllm.v1.kv_offload.base import RequestOffloadingContext
    from vllm.v1.request import Request, RequestStatus

    from furiosa_opt_vllm.decoder.cache.offload import Scheduler, State

    group_cfg = GroupOffloadConfig(
        group_idx=0,
        tokens_per_block=4,
        tokens_per_chunk=8,
        hashes_per_chunk=2,
        kv_event_group_spec=cast("OffloadingEventGroupSpec", cast("object", SimpleNamespace())),
        sliding_window_size_in_chunks=None,
        block_size=4,
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
    )
    cfg = SchedulerOffloadConfig(
        kv_group_configs=(group_cfg,),
        blocks_per_chunk=2,
        tokens_per_hash=4,
        num_workers=1,
        offload_prompt_only=False,
        supports_partial_tail=False,
    )
    req = cast(
        "Request",
        cast(
            "object",
            SimpleNamespace(
                request_id="r0",
                block_hashes=[BlockHash(b"h0"), BlockHash(b"h1"), BlockHash(b"h2")],
                status=RequestStatus.WAITING,
                num_prompt_tokens=16,
                num_tokens=24,
                num_computed_tokens=0,
                kv_transfer_params={"max_offload_tokens": 16},
            ),
        ),
    )
    ctx_fast, ctx_ref = ReqContext("r0"), ReqContext("r0")
    off_ctx = cast("RequestOffloadingContext", cast("object", SimpleNamespace()))
    fast = State(config=cfg, req=req, req_context=ctx_fast, offloading_context=off_ctx)
    ref = RequestOffloadState(config=cfg, req=req, req_context=ctx_ref, offloading_context=off_ctx)

    fast.update_offload_keys()
    ref.update_offload_keys()
    assert fast.group_states[0].offload_keys == ref.group_states[0].offload_keys
    assert ctx_fast._offload_key_positions == ctx_ref._offload_key_positions  # pyright: ignore[reportPrivateUsage]
    assert fast.due == 4 and not fast.capped

    req.status = RequestStatus.RUNNING
    req.block_hashes.extend([BlockHash(b"h3"), BlockHash(b"h4"), BlockHash(b"h5")])
    fast.update_offload_keys()
    assert len(fast.group_states[0].offload_keys) == 2
    assert fast.due == 6 and fast.capped
    req.block_hashes.extend([BlockHash(b"h6"), BlockHash(b"h7")])
    fast.update_offload_keys()
    assert len(fast.group_states[0].offload_keys) == 2

    sched = object.__new__(Scheduler)
    sched.config = cfg
    sched._req_status = {"r0": fast}  # pyright: ignore[reportPrivateUsage]
    sched.settled = set()
    sched.on_compute = cast(
        "OnComputeStoreHandler",
        cast("object", SimpleNamespace(_next_stored_chunk_idxs={"r0": [1]})),
    )

    req.num_computed_tokens = 12
    sched.settle(["r0"])
    assert "r0" not in sched.settled

    req.num_computed_tokens = 16
    sched.settle(["r0"])
    assert "r0" not in sched.settled

    sched.on_compute = cast(
        "OnComputeStoreHandler",
        cast("object", SimpleNamespace(_next_stored_chunk_idxs={"r0": [2]})),
    )
    sched.settle(["r0"])
    assert "r0" in sched.settled


def test_filters_store_offers() -> None:
    """`FilteredOnCompute` drops non-storable newly admitted offers and forwards storable ones."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.events import (
        OffloadingEventGroupSpec,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
        GroupOffloadConfig,
        RequestOffloadState,
        SchedulerOffloadConfig,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.base import (
        StoreJobSink,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.on_compute import (
        OnComputeStoreHandler,
    )
    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import ManagerConfig
    from vllm.v1.kv_offload.base import RequestOffloadingContext
    from vllm.v1.request import Request, RequestStatus

    from furiosa_opt_vllm.decoder.cache.offload import FilteredOnCompute, Scheduler, State

    group_cfg = GroupOffloadConfig(
        group_idx=0,
        tokens_per_block=4,
        tokens_per_chunk=8,
        hashes_per_chunk=2,
        kv_event_group_spec=cast("OffloadingEventGroupSpec", cast("object", SimpleNamespace())),
        sliding_window_size_in_chunks=None,
        block_size=4,
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
    )
    cfg = SchedulerOffloadConfig(
        kv_group_configs=(group_cfg,),
        blocks_per_chunk=2,
        tokens_per_hash=4,
        num_workers=1,
        offload_prompt_only=False,
        supports_partial_tail=False,
    )
    off_ctx = cast("RequestOffloadingContext", cast("object", SimpleNamespace()))

    def _state(req_id: str, computed: int, blocks: list[int]) -> State:
        req = cast(
            "Request",
            cast(
                "object",
                SimpleNamespace(
                    request_id=req_id,
                    block_hashes=[BlockHash(b"h0"), BlockHash(b"h1")],
                    status=RequestStatus.RUNNING,
                    num_prompt_tokens=8,
                    num_tokens=16,
                    num_computed_tokens=computed,
                    kv_transfer_params=None,
                    is_finished=lambda: False,
                ),
            ),
        )
        state = State(
            config=cfg, req=req, req_context=ReqContext(req_id), offloading_context=off_ctx
        )
        state.update_offload_keys()
        state.update_block_id_groups((blocks,))
        return state

    skip_state = _state("r_skip", computed=8, blocks=[1, 2])
    store_state = _state("r_store", computed=0, blocks=[3, 4])
    req_states: dict[str, RequestOffloadState] = {"r_skip": skip_state, "r_store": store_state}

    @final
    class _InnerHandler:
        def __init__(self) -> None:
            self._next_stored_chunk_idxs: dict[str, list[int]] = {"r_skip": [1], "r_store": [0]}
            self.seen: list[dict[str, int]] = []

        def build_store_jobs(
            self,
            scheduler_output: SchedulerOutput,
            _req_states: dict[str, RequestOffloadState],
            _sink: StoreJobSink,
        ) -> None:
            self.seen.append(dict(scheduler_output.num_scheduled_tokens))

    sched = object.__new__(Scheduler)
    sched.config = cfg
    sched.settled = set()
    inner = _InnerHandler()
    filtered = FilteredOnCompute(cast("OnComputeStoreHandler", cast("object", inner)), sched)
    sink = cast("StoreJobSink", cast("object", SimpleNamespace()))

    mixed = cast(
        "SchedulerOutput",
        cast(
            "object",
            SimpleNamespace(
                num_scheduled_tokens={"r_skip": 1, "r_store": 8}, finished_req_ids=set()
            ),
        ),
    )
    filtered.build_store_jobs(mixed, req_states, sink)
    assert inner.seen == [{"r_store": 8}]

    only_skip = cast(
        "SchedulerOutput",
        cast(
            "object",
            SimpleNamespace(num_scheduled_tokens={"r_skip": 1}, finished_req_ids=set()),
        ),
    )
    filtered.build_store_jobs(only_skip, req_states, sink)
    assert inner.seen == [{"r_store": 8}]


def test_tiering_skips_whole_held_keys_with_empty_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """`Tiering.prepare_store` skips whole-tier keys not in primary and returns empty output."""
    from collections.abc import Collection

    from vllm.v1.kv_offload.base import PrepareStoreOutput, StoreTrigger
    from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager

    from furiosa_opt_vllm.decoder.cache.offload import Tiering

    k0, k1, k2 = OffloadKey(b"k0"), OffloadKey(b"k1"), OffloadKey(b"k2")
    primary_held = {k0}
    whole_held = {k0, k1}
    used: list[OffloadKey] = []
    seen: list[list[OffloadKey]] = []

    def fake_prepare(
        _self: TieringOffloadingManager,
        keys: Collection[OffloadKey],
        _req_context: ReqContext,
        *,
        trigger: StoreTrigger,
    ) -> PrepareStoreOutput | None:
        _ = trigger
        seen.append(list(keys))
        return PrepareStoreOutput(
            keys_to_store=[], store_spec=CPULoadStoreSpec([]), evicted_keys=[]
        )

    monkeypatch.setattr(TieringOffloadingManager, "prepare_store", fake_prepare)

    def holds(key: OffloadKey) -> bool:
        return key in primary_held

    whole = cast(
        "offload.Disk",
        cast(
            "object",
            SimpleNamespace(has=whole_held.__contains__, use=used.append),
        ),
    )

    mgr = object.__new__(Tiering)
    mgr.holds = holds
    mgr.shared = []
    mgr.whole = whole
    ctx = ReqContext("r0")

    out_empty = mgr.prepare_store([k1], ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert out_empty is not None
    assert list(out_empty.keys_to_store) == []
    assert used == [k1]
    assert seen == []

    out_delegated = mgr.prepare_store([k0, k1, k2], ctx, trigger=StoreTrigger.ON_COMPUTE)
    assert out_delegated is not None
    assert seen == [[k0, k2]]
    assert used == [k1, k1]


def test_tiering_batched_prefix_and_window_lookup_promote_and_record_metrics() -> None:
    """`Tiering.lookup_prefix` and `lookup_window` batch disk promotions and metric recording."""
    from vllm.v1.kv_offload.base import Locality, Medium, StoreTrigger
    from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

    from furiosa_opt_vllm.decoder.cache.offload import Primary, Tiering

    spec = cast(
        "CPUOffloadingSpec",
        cast(
            "object",
            SimpleNamespace(
                num_chunks=4,
                kv_bytes_per_chunk=64,
                eviction_policy="lru",
                cache_policy_module_path=None,
                kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
            ),
        ),
    )
    primary = Primary(spec)
    keys = [make_offload_key(f"t{i}".encode(), 0) for i in range(4)]

    ctx_seed = ReqContext("seed")
    prepared = primary.prepare_store([keys[0]], ctx_seed, trigger=StoreTrigger.ON_COMPUTE)
    assert prepared is not None
    primary.complete_store([keys[0]], ctx_seed, trigger=StoreTrigger.ON_COMPUTE)
    again = primary.prepare_store([keys[0]], ctx_seed, trigger=StoreTrigger.ON_COMPUTE)
    assert again is not None
    assert list(again.keys_to_store) == []

    disk_keys = {keys[1], keys[2]}

    @final
    class FakeDisk:
        medium = Medium.STORAGE
        locality = Locality.LOCAL
        tier_type = "disk"
        shared = False
        whole = False
        tolerates_off_thread_polling = False

        def set_parent(self, _parent: object) -> None:
            return None

        def get_finished_jobs(self) -> list[object]:
            return []

        def report_demand(self, _parent: object) -> None:
            return None

        def lookup(self, key: OffloadKey, _ctx: ReqContext) -> LookupResult:
            return LookupResult.HIT if key in disk_keys else LookupResult.MISS

    fake_disk = cast("offload.Disk", cast("object", FakeDisk()))
    tiering = Tiering(primary, [fake_disk])

    ctx = ReqContext("req-prefix")
    results = tiering.lookup_prefix(keys, ctx)
    assert results == [
        LookupResult.HIT,
        LookupResult.HIT_PENDING,
        LookupResult.HIT_PENDING,
        LookupResult.MISS,
    ]
    pending = tiering._pending_load_submissions[0]["req-prefix"]  # pyright: ignore[reportPrivateUsage]
    assert pending.keys == [keys[1], keys[2]]
    assert len(pending.chunk_ids) == 2

    ctx_win = ReqContext("req-win")
    assert tiering.lookup_window([keys[0]], sliding_window_size=1, req_context=ctx_win) == 1
    assert tiering.lookup_window(keys[:2], sliding_window_size=2, req_context=ctx_win) is None


def test_advances_cursor_past_cached_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    """`update_state_after_alloc` advances the store cursor past locally cached held chunks."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.events import (
        OffloadingEventGroupSpec,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
        GroupOffloadConfig,
        SchedulerOffloadConfig,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.on_compute import (
        OnComputeStoreHandler,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import ManagerConfig
    from vllm.v1.kv_offload.base import RequestOffloadingContext
    from vllm.v1.request import Request, RequestStatus

    from furiosa_opt_vllm.decoder.cache.offload import Primary, Scheduler, State

    group_cfg = GroupOffloadConfig(
        group_idx=0,
        tokens_per_block=4,
        tokens_per_chunk=8,
        hashes_per_chunk=2,
        kv_event_group_spec=cast("OffloadingEventGroupSpec", cast("object", SimpleNamespace())),
        sliding_window_size_in_chunks=None,
        block_size=4,
        manager_config=ManagerConfig(FullAttentionManager, FullAttentionManager.Params()),
    )
    cfg = SchedulerOffloadConfig(
        kv_group_configs=(group_cfg,),
        blocks_per_chunk=2,
        tokens_per_hash=4,
        num_workers=1,
        offload_prompt_only=False,
        supports_partial_tail=False,
    )
    off_ctx = cast("RequestOffloadingContext", cast("object", SimpleNamespace()))

    def _req_and_state(req_id: str, local_tokens: int) -> tuple[Request, State]:
        req = cast(
            "Request",
            cast(
                "object",
                SimpleNamespace(
                    request_id=req_id,
                    block_hashes=[BlockHash(f"h{i}".encode()) for i in range(6)],
                    status=RequestStatus.WAITING,
                    num_prompt_tokens=24,
                    num_tokens=24,
                    num_computed_tokens=0,
                    kv_transfer_params=None,
                ),
            ),
        )
        state = State(
            config=cfg, req=req, req_context=ReqContext(req_id), offloading_context=off_ctx
        )
        state.update_offload_keys()
        state.num_locally_computed_tokens = local_tokens
        return req, state

    req_full, state_full = _req_and_state("r_full", local_tokens=24)
    req_cap, state_cap = _req_and_state("r_cap", local_tokens=8)
    req_ext, state_ext = _req_and_state("r_ext", local_tokens=16)

    keys = state_full.group_states[0].offload_keys
    assert len(keys) == 3
    held = {keys[0], keys[1]}

    def holds(key: OffloadKey) -> bool:
        return key in held

    def noop_update(
        _self: OffloadingConnectorScheduler,
        _req: Request,
        _blocks: KVCacheBlocks,
        _ext: int,
    ) -> None:
        return None

    primary = object.__new__(Primary)
    monkeypatch.setattr(primary, "holds", holds)
    monkeypatch.setattr(
        OffloadingConnectorScheduler,
        "update_state_after_alloc",
        noop_update,
    )

    next_idxs: dict[str, list[int]] = {}
    sched = object.__new__(Scheduler)
    sched.config = cfg
    sched.partials = {}
    sched.manager = primary
    sched._req_status = {  # pyright: ignore[reportPrivateUsage]
        "r_full": state_full,
        "r_cap": state_cap,
        "r_ext": state_ext,
    }
    sched.on_compute = cast(
        "OnComputeStoreHandler",
        cast("object", SimpleNamespace(_next_stored_chunk_idxs=next_idxs)),
    )
    blocks = cast("KVCacheBlocks", cast("object", SimpleNamespace()))

    sched.update_state_after_alloc(req_full, blocks, num_external_tokens=0)
    assert next_idxs["r_full"] == [2]

    sched.update_state_after_alloc(req_cap, blocks, num_external_tokens=0)
    assert next_idxs["r_cap"] == [1]

    sched.update_state_after_alloc(req_ext, blocks, num_external_tokens=8)
    assert "r_ext" not in next_idxs


def test_lru_eviction_order_pinning_and_promotion() -> None:
    """`LRU` evicts least-recent evictable chunks, preserves pinned order, and promotes on use."""
    from vllm.v1.kv_offload.cpu.policies.base import ChunkStatus

    from furiosa_opt_vllm.decoder.cache.offload import LRU

    policy = LRU(cache_capacity=4)
    ctx = ReqContext("r0")
    keys = [make_offload_key(f"k{i}".encode(), 0) for i in range(4)]
    for idx, key in enumerate(keys):
        chunk = ChunkStatus(chunk_id=idx)
        chunk.ref_cnt = 0
        policy.insert(key, chunk, ctx)

    policy.mark_non_evictable(keys[0])
    evicted = policy.evict(1, protected=set())
    assert evicted is not None
    assert [key for key, _ in evicted] == [keys[1]]
    assert keys[0] in policy.front

    policy.mark_evictable(keys[0])
    assert keys[0] not in policy.front

    policy.use([keys[0]])
    evicted = policy.evict(1, protected={keys[2]})
    assert evicted is not None
    assert [key for key, _ in evicted] == [keys[3]]

    policy.on_request_access([keys[2]], ctx)
    policy.on_request_finished([[keys[2], keys[0]]], set(), set(), ctx)
    evicted = policy.evict(1, protected=set())
    assert evicted is not None
    assert [key for key, _ in evicted] == [keys[0]]


def test_primary_batch_store_load_and_finish_lifecycle() -> None:
    """`Primary` uses `LRU` for batch store/load ref-counting and promotes prefixes on finish."""
    from vllm.v1.kv_offload.base import StoreTrigger
    from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

    from furiosa_opt_vllm.decoder.cache.offload import LRU, Primary

    spec = cast(
        "CPUOffloadingSpec",
        cast(
            "object",
            SimpleNamespace(
                num_chunks=3,
                kv_bytes_per_chunk=64,
                eviction_policy="lru",
                cache_policy_module_path=None,
                kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
            ),
        ),
    )
    primary = Primary(spec)
    assert isinstance(primary._policy, LRU)  # pyright: ignore[reportPrivateUsage]

    keys = [make_offload_key(f"p{i}".encode(), 0) for i in range(4)]
    ctx_store = ReqContext("store-req")
    prepared = primary.prepare_store(keys[:3], ctx_store, trigger=StoreTrigger.ON_COMPUTE)
    assert prepared is not None
    primary.complete_store(keys[:3], ctx_store, success=True, trigger=StoreTrigger.ON_COMPUTE)
    assert all(primary.holds(key) for key in keys[:3])

    ctx_load = ReqContext("load-req")
    for idx, key in enumerate(keys[:2]):
        ctx_load.set_offload_key_position(key, idx)
    load_spec = primary._prepare_load(keys[:2], ctx_load, record_access=True)  # pyright: ignore[reportPrivateUsage]
    assert isinstance(load_spec, CPULoadStoreSpec)
    assert len(load_spec.chunk_ids) == 2

    evict_store = primary.prepare_store([keys[3]], ctx_store, trigger=StoreTrigger.ON_COMPUTE)
    assert evict_store is not None
    assert not primary.holds(keys[2])
    primary.complete_store([keys[3]], ctx_store, success=True, trigger=StoreTrigger.ON_COMPUTE)

    primary.complete_load(keys[:2], ctx_load)
    primary.on_request_finished(ctx_load)
    evicted = primary._policy.evict(1, protected=set())  # pyright: ignore[reportPrivateUsage]
    assert evicted is not None
    assert [key for key, _ in evicted] == [keys[3]]


def test_may_load_async_prompt_threshold() -> None:
    """Async KV loads apply to handed requests and prompts of at least 128 tokens."""
    from vllm.v1.request import Request

    from furiosa_opt_vllm.decoder.cache.manager import PREFILLER
    from furiosa_opt_vllm.decoder.cache.offload import RNGDOffloadingConnector

    connector = object.__new__(RNGDOffloadingConnector)
    short = cast(
        "Request", cast("object", SimpleNamespace(num_prompt_tokens=127, kv_transfer_params=None))
    )
    boundary = cast(
        "Request", cast("object", SimpleNamespace(num_prompt_tokens=128, kv_transfer_params=None))
    )
    handed_short = cast(
        "Request",
        cast("object", SimpleNamespace(num_prompt_tokens=16, kv_transfer_params={PREFILLER: "p0"})),
    )

    assert not connector.may_load_async(short)
    assert connector.may_load_async(boundary)
    assert connector.may_load_async(handed_short)
