"""vLLM sequence-row metadata and shared decoder-boundary records."""

from dataclasses import dataclass
from typing import Generic, TypeVar

from furiosa_opt_engine.framework import ScheduledInputRow, ScheduledSequence

Identity = TypeVar("Identity", int, str)


@dataclass(frozen=True, slots=True)
class Row(Generic[Identity]):
    """One sequence position and whether it ends the scheduled sequence chunk."""

    sequence: Identity
    position: int
    last_in_sequence_chunk: bool


__all__ = ["Row", "ScheduledInputRow", "ScheduledSequence"]
