"""Shared framing, option refusal and completion retention for frontend adapters."""

import typing

if typing.TYPE_CHECKING:
    import furiosa_opt_engine as engine

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, Generic, NamedTuple, Protocol, TypeVar

if TYPE_CHECKING:
    import furiosa_opt_engine as engine

__all__ = [
    "OptionRefused",
    "ScheduledInputRow",
    "ScheduledSequence",
    "SubmissionTracker",
    "TokenFraming",
    "prefer_logits",
]


class TokenFraming(NamedTuple):
    """Flat host-token count and per-sequence scheduled and total lengths."""

    token_count: int
    lengths: Sequence[int]
    totals: Sequence[int]


class ScheduledInputRow(NamedTuple):
    """One scheduled token row, addressed through sequence and token-source indexes."""

    sequence_index: int
    position: int
    last_in_sequence_chunk: bool
    source_index: int
    source_row: int


class ScheduledSequence(NamedTuple):
    """One scheduled sequence's cache blocks and adapter slot."""

    cache_blocks: Sequence[Sequence[int]]
    adapter_index: int | None


class OptionRefused(ValueError):
    """Identify an unsupported option and the requirement that refused it."""

    frontend: ClassVar[str]

    def __init__(self, option: str, requirement: str) -> None:
        super().__init__(option, requirement)
        self.option = option
        self.requirement = requirement

    def __str__(self) -> str:
        return f"{self.frontend} {self.requirement}"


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


def prefer_logits(checkpoint: "engine.Checkpoint", **options: typing.Any) -> "engine.Decoder":
    """Select registered logits, retaining the default executable for token-only models."""
    import furiosa_opt_engine as engine

    default = engine.Decoder(checkpoint, **options)
    try:
        return engine.Decoder(checkpoint, **options, output=engine.decoder.Output.LOGITS)
    except NotImplementedError:
        return default
