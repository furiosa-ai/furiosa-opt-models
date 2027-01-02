"""Submitted cache copies, waited for when a later one of their job is refused."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from furiosa_opt_vllm.decoder.cache.offload import Jobs

if TYPE_CHECKING:
    from collections.abc import Iterator


class Copy:
    """A submitted copy that runs until something waits for it."""

    ended = False

    def done(self) -> bool:
        return self.ended

    def wait(self) -> None:
        self.ended = True


@pytest.mark.parametrize("error", [RuntimeError, BufferError, ValueError])
def test_waits_for_submitted_copies_when_one_is_refused(error: type[Exception]) -> None:
    """A refused copy raises its own error once the copies before it ended, and leaves no job."""
    copies = [Copy(), Copy()]

    def transfers() -> Iterator[Copy]:
        yield from copies
        raise error("refused")

    jobs = Jobs()
    with pytest.raises(error, match="refused"):
        jobs.submit(7, transfers(), 64)
    assert all(copy.done() for copy in copies)
    assert jobs.finished() == []
