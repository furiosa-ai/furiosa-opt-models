"""Where a sequence's keys and values lie on each side of a transfer, and the copies that move them.

- The consumer's cache is the engine's: every paged layer of a group back to back, each layer its
  blocks back to back, a block `block` positions of one key then one value each. A position of one
  layer is a `row`: `page // block` bytes.
- The producer stages a sequence in the same row format, position after position from position 0,
  each layer `stride` bytes after the previous one. Staging is contiguous while the consumer's
  blocks are wherever its scheduler assigned them, so a transfer is one copy for each run of
  consecutive blocks of each layer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import pairwise


@dataclass(frozen=True)
class Geometry:
    """One cache group as its consumer stores it."""

    layers: int
    """Layers the group caches."""
    layer_bytes: int
    """Bytes from one layer's first block to the next layer's."""
    page: int
    """Bytes one block of one layer spans."""
    block: int
    """Positions a block holds."""

    def __post_init__(self) -> None:
        if min(self.layers, self.layer_bytes, self.page, self.block) <= 0:
            raise ValueError("a cache geometry has positive sizes")
        if self.page % self.block or self.layer_bytes % self.page:
            raise ValueError("a page holds whole rows and a layer whole pages")

    @property
    def row(self) -> int:
        """Bytes of one position's key and value in one layer."""
        return self.page // self.block

    @property
    def blocks(self) -> int:
        """Blocks a layer holds."""
        return self.layer_bytes // self.page

    def stride(self, positions: int) -> int:
        """Bytes between layers of a staged sequence of `positions` positions: its rows, rounded up
        to whole pages so that every layer starts page aligned."""
        return -(-positions * self.row // self.page) * self.page


@dataclass(frozen=True)
class Copy:
    """Bytes to move: from `source` in the staged sequence to `target` in the memory region that
    holds the `layer`-th layer of the consumer's group."""

    source: int
    target: int
    length: int
    layer: int = 0


def layer_index(name: str) -> int:
    """The index of the model layer the cache `name` belongs to: the first component of the dotted
    name that is a number, as in `model.layers.7.self_attn.attn`. A digit of another component,
    such as the 3 of `qwen3.layers.7`, is none.

    Raises `ValueError` when no component is a number.
    """
    for part in re.split(r"[.\[\]]", name):
        if part.isascii() and part.isdigit():
            return int(part)
    raise ValueError(f"cache layer {name!r} names no layer index")


def extents(addresses: list[int], size: int) -> tuple[list[tuple[int, int]], list[int]]:
    """Where layers of `size` bytes at `addresses` lie, without the bytes between them: each
    `(start, length)` run of layers that lie back to back, in address order, and for each layer
    the index of its run. A region a run makes holds cache bytes only, however far apart the
    layers lie.

    Raises `ValueError` for layers that overlap.
    """
    if size <= 0 or not addresses:
        raise ValueError("a group has layers, of a size")
    order = sorted(range(len(addresses)), key=addresses.__getitem__)
    spans: list[tuple[int, int]] = []
    owners = [0] * len(addresses)
    for layer in order:
        address = addresses[layer]
        if spans:
            start, length = spans[-1]
            if address < start + length:
                raise ValueError("cache layers overlap")
            if address == start + length:
                spans[-1] = (start, length + size)
                owners[layer] = len(spans) - 1
                continue
        spans.append((address, size))
        owners[layer] = len(spans) - 1
    return spans, owners


def routed(copies: list[Copy], regions: list[int], base: int = 0) -> list[tuple[int, list[Copy]]]:
    """`copies` by the region each one's layer lies in, of `regions`, a group's region layer by
    layer: one `(region, copies)` for each region, the copies' sources moved `base` bytes on."""
    found: dict[int, list[Copy]] = {}
    for copy in copies:
        moved = Copy(copy.source + base, copy.target, copy.length, copy.layer)
        found.setdefault(regions[copy.layer], []).append(moved)
    return list(found.items())


def runs(blocks: list[int]) -> list[tuple[int, int, int]]:
    """`blocks`, a sequence's blocks in position order, as `(index, block, count)` runs of
    consecutive blocks: `count` blocks from `block`, which hold the sequence's blocks from
    `index`."""
    starts = [i for i in range(len(blocks)) if i == 0 or blocks[i] != blocks[i - 1] + 1]
    return [(start, blocks[start], end - start) for start, end in pairwise([*starts, len(blocks)])]


def plan(
    geometry: Geometry, blocks: list[int], positions: int, starts: list[int] | None = None
) -> list[Copy]:
    """The copies that move the first `positions` positions of a staged sequence into `blocks`,
    the consumer's blocks of the sequence in position order, layer by layer. Layer `l` of the
    consumer starts at `starts[l]` of its region, by default `l * geometry.layer_bytes`.

    Raises `ValueError` for blocks that cannot hold the positions, lie outside the group, or repeat.
    """
    if starts is None:
        starts = [layer * geometry.layer_bytes for layer in range(geometry.layers)]
    if len(starts) != geometry.layers:
        raise ValueError("a group names one start for each of its layers")
    needed = -(-positions // geometry.block)
    if positions <= 0 or needed > len(blocks):
        raise ValueError(f"{len(blocks)} blocks do not hold {positions} positions")
    used = blocks[:needed]
    if len(set(used)) != len(used) or not all(0 <= block < geometry.blocks for block in used):
        raise ValueError("a sequence's blocks are distinct blocks of the group")
    stride = geometry.stride(positions)
    copies: list[Copy] = []
    for layer in range(geometry.layers):
        for index, block, count in runs(used):
            first = index * geometry.block
            rows = min(count * geometry.block, positions - first)
            copies.append(
                Copy(
                    source=layer * stride + first * geometry.row,
                    target=starts[layer] + block * geometry.page,
                    length=rows * geometry.row,
                    layer=layer,
                )
            )
    return copies
