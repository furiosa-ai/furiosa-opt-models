"""SGLang batch inputs; only scheduled row records cross the Python/Rust boundary."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast, final

import torch
from typing_extensions import override

from furiosa_opt_engine.framework import ScheduledInputRow, ScheduledSequence, TokenFraming


@dataclass(frozen=True, slots=True)
class ScheduledBatch:
    """Scheduler framing plus its source tensor, converted to host IDs only when needed."""

    input_ids: torch.Tensor
    token_framing: TokenFraming

    @classmethod
    def parse(
        cls, input_ids: torch.Tensor, lengths: Sequence[int], totals: Sequence[int]
    ) -> "ScheduledBatch":
        """Snapshot token values and framing metadata before the scheduler reuses its inputs."""
        return cls(
            input_ids.clone(),
            TokenFraming(input_ids.numel(), tuple(lengths), tuple(totals)),
        )

    @property
    def lengths(self) -> tuple[int, ...]:
        return tuple(self.token_framing.lengths)

    @property
    def cached(self) -> tuple[int, ...]:
        totals = self.token_framing.totals
        return tuple(
            totals[index] - length if index < len(totals) else 0
            for index, length in enumerate(self.lengths)
        )

    def host_token_ids(self, rows: Sequence[int]) -> list[int]:
        """Copy only scheduled rows that lack a device token source; zero-fill the rest."""
        valid = [row for row in rows if 0 <= row < self.token_framing.token_count]
        selected = cast("list[int]", self.input_ids[valid].tolist()) if valid else []
        host = [0] * self.token_framing.token_count
        for row, token in zip(valid, selected, strict=True):
            host[row] = token
        return host


@dataclass(frozen=True, slots=True)
class SequenceInputRows:
    """Flattened token rows created by SGLang's speculative verification adapter."""

    flat_tokens: tuple[int, ...]
    lengths: tuple[int, ...]
    cached: tuple[int, ...]

    @classmethod
    def from_rows(
        cls, tokens: Sequence[Sequence[int]], cached: Sequence[int]
    ) -> "SequenceInputRows":
        rows = tuple(tuple(row) for row in tokens)
        return cls(
            tuple(token for row in rows for token in row),
            tuple(len(row) for row in rows),
            tuple(cached),
        )

    @property
    def token_framing(self) -> None:
        return None

    def host_token_ids(self, rows: Sequence[int]) -> list[int]:
        """Copy host rows and leave positions backed by decoder submissions as zero."""
        host = [0] * len(self.flat_tokens)
        for row in rows:
            if 0 <= row < len(host):
                host[row] = self.flat_tokens[row]
        return host


@final
class Framing(ValueError):
    """The scheduled lengths fail to partition the flat framework token buffer."""

    def __init__(
        self, tokens: int, scheduled: int, lengths: tuple[int, ...], totals: tuple[int, ...]
    ) -> None:
        super().__init__(tokens, scheduled, lengths, totals)
        self.tokens = tokens
        self.scheduled = scheduled
        self.lengths = lengths
        self.totals = totals

    @override
    def __str__(self) -> str:
        return (
            f"scheduled input lengths {self.lengths} must be positive, within the sequence "
            f"lengths {self.totals} and partition {self.tokens} tokens, got {self.scheduled} rows"
        )


def raise_framing(error: ValueError) -> None:
    """Expose Rust framing refusals as SGLang's stable framework exception."""
    names = ("tokens", "scheduled", "lengths", "totals")
    if all(hasattr(error, name) for name in names):
        raise Framing(
            error.tokens,
            error.scheduled,
            tuple(error.lengths),
            tuple(error.totals),
        ) from error
    raise error


__all__ = [
    "Framing",
    "ScheduledBatch",
    "ScheduledInputRow",
    "ScheduledSequence",
    "SequenceInputRows",
    "raise_framing",
]
