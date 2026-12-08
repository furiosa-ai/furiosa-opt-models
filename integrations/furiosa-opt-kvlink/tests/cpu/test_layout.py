"""The copies a transfer makes, checked by moving bytes between two byte arrays."""

from __future__ import annotations

import pytest

from furiosa_opt_kvlink.layout import Copy, Geometry, plan, runs

pytestmark = pytest.mark.cpu

# Two layers of eight blocks; a block is four positions of six bytes.
GEOMETRY = Geometry(layers=2, layer_bytes=8 * 24, page=24, block=4)


def staged(positions: int) -> bytearray:
    """A staged sequence whose every row byte names its layer and position."""
    stride = GEOMETRY.stride(positions)
    data = bytearray(GEOMETRY.layers * stride)
    for layer in range(GEOMETRY.layers):
        for position in range(positions):
            start = layer * stride + position * GEOMETRY.row
            data[start : start + GEOMETRY.row] = bytes([16 * (layer + 1) + position]) * GEOMETRY.row
    return data


def test_runs_group_consecutive_blocks() -> None:
    assert runs([5, 6, 7, 2, 3, 9]) == [(0, 5, 3), (3, 2, 2), (5, 9, 1)]
    assert runs([4]) == [(0, 4, 1)]
    assert runs([]) == []


@pytest.mark.parametrize(
    ("blocks", "positions"),
    [([0, 1, 2], 12), ([5, 6, 1, 7], 14), ([3], 1), ([7, 0, 4], 9)],
)
def test_plan_puts_each_position_in_its_block(blocks: list[int], positions: int) -> None:
    source = staged(positions)
    target = bytearray(GEOMETRY.layers * GEOMETRY.layer_bytes)
    for copy in plan(GEOMETRY, blocks, positions):
        target[copy.target : copy.target + copy.length] = source[
            copy.source : copy.source + copy.length
        ]
    for layer in range(GEOMETRY.layers):
        for position in range(positions):
            block, slot = blocks[position // GEOMETRY.block], position % GEOMETRY.block
            start = layer * GEOMETRY.layer_bytes + block * GEOMETRY.page + slot * GEOMETRY.row
            assert target[start : start + GEOMETRY.row] == bytes(
                [16 * (layer + 1) + position]
            ) * GEOMETRY.row
    # Nothing else was written.
    written = GEOMETRY.layers * positions * GEOMETRY.row
    assert sum(1 for byte in target if byte) == written


def test_plan_copies_once_a_run_a_layer() -> None:
    copies = plan(GEOMETRY, [2, 3, 4, 6], 16)
    assert copies[:2] == [Copy(0, 2 * 24, 12 * 6), Copy(12 * 6, 6 * 24, 4 * 6)]
    assert len(copies) == 2 * GEOMETRY.layers


@pytest.mark.parametrize(
    ("blocks", "positions"),
    [([0], 5), ([0, 0], 8), ([8], 1), ([-1], 1), ([0], 0)],
)
def test_plan_refuses_blocks_that_do_not_hold_the_positions(
    blocks: list[int], positions: int
) -> None:
    with pytest.raises(ValueError):
        _ = plan(GEOMETRY, blocks, positions)


def test_geometry_refuses_partial_rows() -> None:
    with pytest.raises(ValueError):
        _ = Geometry(layers=1, layer_bytes=48, page=25, block=4)


def test_plan_places_each_layer_at_its_start() -> None:
    geometry = Geometry(layers=3, layer_bytes=8 * 64, page=64, block=16)
    starts = [4096, 0, 1024]
    copies = plan(geometry, [5, 6, 2], 40, starts)
    assert [copy.target for copy in copies] == [
        start + block * geometry.page for start in starts for block in (5, 2)
    ]
    # Staging stays layer after layer wherever the consumer's layers lie.
    assert [copy.source for copy in copies] == [
        copy.source for copy in plan(geometry, [5, 6, 2], 40)
    ]


def test_plan_refuses_starts_that_miss_a_layer() -> None:
    geometry = Geometry(layers=3, layer_bytes=8 * 64, page=64, block=16)
    with pytest.raises(ValueError, match="one start"):
        plan(geometry, [0], 16, [0, 512])
