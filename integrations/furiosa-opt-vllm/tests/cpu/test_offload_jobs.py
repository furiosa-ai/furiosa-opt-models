"""KV offloading transfer job accounting and adjacent block coalescing run without a device."""

from __future__ import annotations

from typing import final

import numpy as np
import pytest
from vllm.v1.kv_offload.base import GPULoadStoreSpec
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec

from furiosa_opt_vllm import cache
from furiosa_opt_vllm.offload import worker


@final
class FakeCopy:
    """A stand-in for `worker.Copy` whose completion or failure is controlled by the test."""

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
    """A minimal host tier returning pre-seeded `FakeCopy` instances for `worker.Handler`."""

    block = 64

    def __init__(self, copies: list[FakeCopy]) -> None:
        self._copies = iter(copies)
        self.submitted: list[tuple[bool, worker.Pairs]] = []

    def transfer(self, pairs: worker.Pairs, store: bool) -> FakeCopy:
        self.submitted.append((store, pairs))
        return next(self._copies)

    def expect(self, slots: list[int]) -> list[worker.Landing]:
        return []

    def cancel(self, slots: list[int]) -> None:
        return None

    def check(self, job: int, pairs: worker.Pairs) -> None:
        return None


def _specs(block: int, slot: int) -> tuple[GPULoadStoreSpec, CPULoadStoreSpec]:
    gpu = GPULoadStoreSpec(
        block_ids=np.array([block], dtype=np.int64),
        group_sizes=np.array([1], dtype=np.int64),
        block_indices=np.array([0], dtype=np.int64),
    )
    cpu = CPULoadStoreSpec([slot])
    return gpu, cpu


def _handler(*copies: FakeCopy) -> worker.Handler:
    handler = worker.Handler(FakeHost(list(copies)), groups=1, blocks_per_chunk=1)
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


@pytest.mark.parametrize(
    ("blocks", "rows", "chips", "moved"),
    [
        ([4, 5, 6], [10, 11, 12], 1, [(4, 10, 3)]),
        ([4, 5, 7, 8], [0, 1, 2, 3], 1, [(4, 0, 2), (7, 2, 2)]),
        ([4, 5, 6], [0, 1, 3], 1, [(4, 0, 2), (6, 3, 1)]),
        ([6, 5, 4], [0, 1, 2], 1, [(6, 0, 1), (5, 1, 1), (4, 2, 1)]),
        ([4, 5], [0, 1], 2, [(4, 0, 1), (5, 1, 1)]),
    ],
    ids=["adjacent", "block-gap", "row-gap", "descending", "two-chips"],
)
def test_moves_adjacent_blocks_in_one_copy(
    blocks: list[int], rows: list[int], chips: int, moved: list[tuple[int, int, int]]
) -> None:
    """Adjacent blocks coalesce on one chip and stay single-block on multi-chip caches."""
    assert cache.runs(blocks, rows, chips) == moved
