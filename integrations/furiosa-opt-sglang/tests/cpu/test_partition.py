"""Scheduled rows split into calls the engine decoder admits."""

import pytest

from furiosa_opt_sglang.generation.sequence import partition


@pytest.mark.parametrize(
    ("lengths", "budget", "slots", "sizes"),
    [
        # Sixteen short prompts fit the row budget but not eight prompt slots.
        ([4] * 16, 128, 8, [32, 32]),
        # Decode rows take no slot.
        ([1] * 16, 128, 8, [16]),
        ([1] * 4 + [4] * 9, 128, 8, [36, 4]),
        # The row budget still splits a long prompt.
        ([200, 4], 128, 8, [128, 76]),
        ([4] * 16, 128, None, [64]),
    ],
)
def test_partition(lengths: list[int], budget: int, slots: int | None, sizes: list[int]) -> None:
    """Calls keep every row once and in order, within the row budget and the prompt slots."""
    calls = list(partition(lengths, budget, slots))
    assert [len(rows) for rows in calls] == sizes
    assert [row for rows in calls for row in rows] == [
        (i, offset) for i, length in enumerate(lengths) for offset in range(length)
    ]
