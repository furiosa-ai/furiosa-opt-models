"""The tokens SGLang schedules, copied out of its mutable batch."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice


@dataclass(frozen=True, slots=True)
class Inputs:
    """Each scheduled request's appended tokens and the positions it already caches."""

    tokens: tuple[tuple[int, ...], ...]
    cached: tuple[int, ...]

    @classmethod
    def parse(cls, tokens: Sequence[int], lengths: Sequence[int], totals: Sequence[int]) -> Inputs:
        """Split the flat `tokens` by each request's `lengths`, whose sequences then hold `totals`
        positions, refusing counts that do not partition them."""
        if (
            sum(lengths) != len(tokens)
            or len(lengths) != len(totals)
            or any(not 0 < length <= total for length, total in zip(lengths, totals, strict=True))
        ):
            raise ValueError(
                f"scheduled input lengths {tuple(lengths)} must be positive, within the sequence "
                f"lengths {tuple(totals)} and partition {len(tokens)} tokens"
            )
        remaining = iter(tokens)
        return cls(
            tuple(tuple(islice(remaining, length)) for length in lengths),
            tuple(total - length for length, total in zip(lengths, totals, strict=True)),
        )
