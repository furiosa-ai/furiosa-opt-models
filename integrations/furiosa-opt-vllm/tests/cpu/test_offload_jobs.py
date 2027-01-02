"""KV offloading job accounting and page submission run without a device."""

from __future__ import annotations

from typing import TYPE_CHECKING, final

import pytest

from furiosa_opt_vllm.decoder.cache.offload import worker

if TYPE_CHECKING:
    from collections.abc import Iterator


@final
class Copies:
    """A stand-in for the engine's `Transfer` whose copies end, or fail, when the test says."""

    def __init__(self, failure: RuntimeError | None = None) -> None:
        self.ended = False
        self.waited = False
        self.failure = failure

    def done(self) -> bool:
        if self.failure is not None:
            raise self.failure
        return self.ended

    def wait(self) -> None:
        self.waited = True
        if self.failure is not None:
            raise self.failure
        self.ended = True


def jobs(*copies: Copies) -> worker.Jobs:
    """Jobs 0, 1, ... each running one of `copies`, of 64 bytes."""
    running = worker.Jobs()
    for job_id, transfer in enumerate(copies):
        running.submit(job_id, [transfer], 64)
    return running


def test_reports_each_job_once_it_ends() -> None:
    """A poll skips running jobs and reports each finished job once in completion order."""
    first, second = Copies(), Copies()
    running = jobs(first, second)
    assert running.finished() == []
    second.ended = True
    assert [result.job_id for result in running.finished()] == [1]
    assert running.finished() == []
    first.ended = True
    (result,) = running.finished()
    assert (result.job_id, result.success, result.transfer_size) == (0, True, 64)
    assert running.finished() == []


def test_reports_job_once_every_copy_ends() -> None:
    """A job's copies end in any order, and the job ends with the last of them."""
    first, middle, last = Copies(), Copies(), Copies()
    running = worker.Jobs()
    running.submit(0, [first, middle, last], 192)
    last.ended = True
    assert running.finished() == []
    first.ended = True
    assert running.finished() == []
    middle.ended = True
    assert [result.job_id for result in running.finished()] == [0]


def test_waits_only_for_named_jobs() -> None:
    """A wait ends the named jobs alone and leaves their reports to the next poll."""
    first, second = Copies(), Copies()
    running = jobs(first, second)
    running.wait({0, 7})
    assert (first.waited, second.waited) == (True, False)
    assert [result.job_id for result in running.finished()] == [0]


def test_waits_for_each_copy_of_a_failed_job() -> None:
    """A wait that finds a failed copy waits for later copies, then raises the first failure."""
    copies = (Copies(RuntimeError("first")), Copies(), Copies(RuntimeError("third")))
    running = worker.Jobs()
    running.submit(0, copies, 192)
    with pytest.raises(RuntimeError, match="first"):
        running.wait({0})
    assert all(transfer.waited for transfer in copies)


def test_failed_submission_waits_for_submitted_copies() -> None:
    """A copy failing to submit waits for earlier submitted copies before raising."""
    first, second = Copies(RuntimeError("copy failed")), Copies()

    def submitted() -> Iterator[Copies]:
        yield first
        yield second
        raise RuntimeError("submission failed")

    running = worker.Jobs()
    with pytest.raises(RuntimeError, match="submission failed") as error:
        running.submit(0, submitted(), 192)
    assert error.value.__cause__ is first.failure
    assert (first.waited, second.waited) == (True, True)
    assert running.finished() == []


def test_raises_failed_copy() -> None:
    """A poll that finds a failed copy raises its error instead of reporting the job."""
    failure = RuntimeError("copy failed")
    running = jobs(Copies(), Copies(failure))
    with pytest.raises(RuntimeError, match="copy failed"):
        _ = running.finished()


def test_shutdown_ends_every_job_then_raises() -> None:
    """Shutdown waits for every job, then raises the first failure among them."""
    copies = (Copies(RuntimeError("first")), Copies(), Copies(RuntimeError("second")))
    running = jobs(*copies)
    with pytest.raises(RuntimeError, match="first"):
        running.shutdown()
    assert all(transfer.waited for transfer in copies)
    assert running.finished() == []


def test_transfer_submits_adjacent_blocks_in_one_engine_request() -> None:
    """The adapter gives the engine ordered pages together for its coalescing path."""
    submissions = []
    transfer = object()

    class Copier:
        def copy_in(self, pages, host):
            submissions.append((pages, host))
            return transfer

    host = worker.Host.__new__(worker.Host)
    host.blocks = 4
    host.group_indices = {0: (0,)}
    host.host_cache = object()
    host.copier = Copier()
    groups = [
        worker.GroupWork(
            group_id=0,
            chunks=(
                worker.ChunkWork(
                    chunk_id=1,
                    device_blocks=(4, 5, 6),
                    host_slots=(0, 1, 2),
                ),
            ),
        )
    ]

    assert list(host.transfers(groups, store=False)) == [transfer]
    assert submissions == [([(4, [(0, 4)]), (5, [(0, 5)]), (6, [(0, 6)])], host.host_cache)]


def test_step_loads_share_one_copy_and_report_each_job() -> None:
    from vllm.v1.kv_offload.base import GPULoadStoreSpec
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec

    submissions = []
    transfer = Copies()

    class Copier:
        def copy_in(self, pages, host):
            submissions.append((pages, host))
            return transfer

    host = worker.Host.__new__(worker.Host)
    host.blocks = 2
    host.chunks = 4
    host.device_blocks = 8
    host.group_indices = {0: (0,)}
    host.group_page_bytes = {0: 16}
    host.host_cache = object()
    host.copier = Copier()
    host.jobs = worker.Jobs()

    host.submit_loads(
        [
            (7, CPULoadStoreSpec([1]), GPULoadStoreSpec([4, 5], [2], [0])),
            (3, CPULoadStoreSpec([2]), GPULoadStoreSpec([6], [1], [0])),
        ]
    )

    assert submissions == [([(2, [(0, 4)]), (3, [(0, 5)]), (4, [(0, 6)])], host.host_cache)]
    assert host.jobs.finished() == []
    transfer.ended = True
    assert [(result.job_id, result.transfer_size) for result in host.jobs.finished()] == [
        (7, 32),
        (3, 16),
    ]
    assert host.jobs.finished() == []


def test_poll_drains_every_copy_of_a_failed_job() -> None:
    """A poll that finds one failed copy waits for every submitted copy before it raises."""
    copies = (Copies(), Copies(RuntimeError("copy failed")), Copies())
    copies[0].ended = True
    running = worker.Jobs()
    running.submit(0, copies, 192)

    with pytest.raises(RuntimeError, match="copy failed"):
        _ = running.finished()

    assert all(transfer.waited for transfer in copies)
