"""Records shared by framework adapters and the decoder's scheduled-batch binding."""

from collections.abc import Sequence
from typing import NamedTuple

__all__ = ["TokenFraming", "ScheduledInputRow", "ScheduledSequence"]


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
