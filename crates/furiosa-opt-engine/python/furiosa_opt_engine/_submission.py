"""Retain decoder submissions across Python adapter calls."""

from collections.abc import Sequence
from typing import Generic, Protocol, TypeVar

SubmissionT = TypeVar("SubmissionT")


class SubmissionDecoder(Protocol[SubmissionT]):
    def prune_submissions(self, submissions: Sequence[SubmissionT], /) -> list[SubmissionT]: ...

    def wait_submissions(self, submissions: Sequence[SubmissionT], /) -> None: ...


class SubmissionTracker(Generic[SubmissionT]):
    """Keep accepted decoder submissions alive until their Rust completions finish."""

    inflight: list[SubmissionT]
    _decoder: SubmissionDecoder[SubmissionT]

    def init_submissions(self, decoder: SubmissionDecoder[SubmissionT]) -> None:
        self.inflight = []
        self._decoder = decoder

    def retain(self, submission: SubmissionT) -> SubmissionT:
        """Retain one submission and return it for inline adapter use."""
        self.retain_many([submission])
        return submission

    def retain_many(self, submissions: list[SubmissionT]) -> None:
        """Retain submissions and poll older completions through one batched Rust call."""
        self.inflight.extend(submissions)
        if self.inflight:
            self.inflight = self._decoder.prune_submissions(self.inflight)

    def drain(self) -> None:
        """Wait for every retained submission before releasing its model or cache storage."""
        try:
            if self.inflight:
                self._decoder.wait_submissions(self.inflight)
        finally:
            self.inflight.clear()
