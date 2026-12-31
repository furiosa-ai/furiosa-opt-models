"""Cache blocks and the host rows they move to or from, coalesced into copies."""

from __future__ import annotations

import pytest

from furiosa_opt_vllm.decoder.cache.offload import Host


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
    assert Host.runs(blocks, rows, chips) == moved
