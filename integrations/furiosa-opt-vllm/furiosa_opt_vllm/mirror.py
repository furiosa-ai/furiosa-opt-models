"""The mirrors of a cache that keeps each block on one chip: the blocks that hold a request's
history on the chips that do not hold its blocks while its rows run there.

- A request of more rows than a launch holds on its owner runs on every chip, as a prompt chunk or
  parted over the chips beside the step's other rows, and reads its history on every chip: each
  group's at its blocks in the chip's own run, on the owner's chip its own blocks and on another its
  mirrors there, which the scheduler leases for those steps. Each such call writes the request's
  records on every chip; a step runs its other rows on its owner's chip alone, and the prefix cache
  and the host tier keep its blocks there, so the mirrors hold a request's history only as far as
  the calls on every chip wrote it.
- Before a call that runs such rows, `Mirrors.cover` copies from the owner's chip to every other
  chip's mirrors, directly between devices, the pages of the positions the mirrors miss; the copies
  finish before the call.
- On a cache of lanes the call itself moves each record a parted row reads from the chip that holds
  it, and keeps every mirror's whole history current: a cover moves the tables of whole histories
  alone, once a turn, and a windowed table's records reach the chips that read them in the call.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Final, final

import furiosa_opt_engine as engine

if TYPE_CHECKING:
    from collections.abc import Sequence

COPY_LIMIT: Final = (4 << 30) - 4096


@dataclass(frozen=True, slots=True)
class Group:
    """A cache group's layers, the bytes and positions a page of one layer holds, and the positions
    before its own that a row reads."""

    layers: Sequence[engine.HbmBuffer]
    page: int
    positions: int
    window: engine.decoder.Window | None = None

    def reach(self, position: int) -> int:
        """The first position a row at `position` reads, as the engine stages its window."""
        match self.window:
            case None:
                return 0
            case engine.decoder.Window.Sliding(positions=positions):
                return max(0, position - positions)
            case engine.decoder.Window.Groups(size=size, count=count):
                return max(0, position - position % size - (count - 1) * size)
            case window:
                raise NotImplementedError(f"the cover reads no window {window!r}")

    def units(
        self,
        blocks: Sequence[int],
        mirrors: Sequence[Sequence[int]],
        run: int,
        span: tuple[int, int],
    ) -> list[list[int]]:
        """The pages that hold positions `span` of a request that names `blocks` in the group, in
        position order, each at its block's place in the owner's run, then at its mirror's place in
        each other chip's, whose `mirrors` follow `blocks`; none where it names vLLM's null block
        or no mirror."""
        start, end = span
        first, last = start // self.positions, -(-end // self.positions)
        return [
            [blocks[index] % run, *(mirror[index] % run for mirror in mirrors)]
            for index in range(first, min(last, len(blocks)))
            if blocks[index] != 0 and all(mirror[index] != 0 for mirror in mirrors)
        ]


def alone(decoder: engine.Decoder) -> int:
    """The most of a request's rows a call of `decoder` runs on the request's own chip: the engine
    runs more on every chip, in launches of their own as prompt chunks or parted over the chips."""
    return min(decoder.shared, decoder.rows // decoder.chips)


@final
class Mirrors:
    """The mirrors of `cache`, a cache of `chips` chips of `device` that keeps each block on one,
    and the positions each request's mirrors hold; a request of more rows than `alone` runs on
    every chip."""

    def __init__(
        self, cache: engine.decoder.Cache, device: engine.Device, chips: int, alone: int
    ) -> None:
        spec = cache.spec
        self.cache = cache
        self.device = device
        self.chips = chips
        self.alone = alone
        self.failed: dict[str, RuntimeError] = {}
        self.run = cache.blocks // chips
        storage = iter(cache.layers)
        pages = spec.pages
        lanes = list(storage) if pages else []
        if len(set(pages)) > 1:
            raise NotImplementedError("the cover moves lanes of one page size")
        moved: set[tuple[int, engine.decoder.Window | None]] = set()
        self.groups: list[Group] = []
        for group in spec.groups:
            if not isinstance(group.kind, engine.decoder.Kind.Paged):
                raise NotImplementedError("a cache of one copy a chip holds paged groups")
            pool = spec.pools[group.pool]
            if pages:
                # A block is a page of every lane: the first group of its table moves it.
                table = (pool.block, group.window)
                layers = [] if table in moved or group.window is not None else lanes
                moved.add(table)
                self.groups.append(Group(layers, pages[0], pool.block, group.window))
                continue
            layers = list(islice(storage, len(group.layers)))
            self.groups.append(Group(layers, pool.bytes, pool.block, group.window))
        self.covered: dict[str, int] = {}
        # A cache of lanes lays each table's block as its pages say.
        self.pages = [
            None
            if not group.layers
            else cache.pages(at)
            if pages
            else engine.Pages([(layer, group.page) for layer in group.layers], self.run)
            for at, group in enumerate(self.groups)
        ]

    @classmethod
    def of(
        cls, cache: engine.decoder.Cache, decoder: engine.Decoder, device: engine.Device
    ) -> Mirrors | None:
        """The mirrors of `cache`, which `decoder`'s calls read on `device`, when it keeps each
        block on one chip."""
        if cache.spec.copies != engine.decoder.Copies.ONE:
            return None
        return cls(cache, device, decoder.chips, alone(decoder))

    def cover(
        self,
        request: str,
        blocks: Sequence[Sequence[int]],
        mirrors: Sequence[Sequence[Sequence[int]]],
        end: int,
    ) -> None:
        """Copies the pages of `request`'s positions before `end` that its mirrors miss from the
        owner's chip, the chip of its first block, onto every other chip; `blocks` names its blocks
        in each group, and `mirrors` its mirrors on each chip, empty on the owner's."""
        start = self.covered.get(request, 0)
        if request in self.failed:
            raise self.failed[request]
        if start >= end:
            return
        owner = next((block // self.run for named in blocks for block in named if block != 0), None)
        if owner is None:
            raise ValueError(f"request {request} names no block of a paged group")
        others = [chip for chip in range(self.chips) if chip != owner]
        copies: list[
            tuple[
                engine.HbmBuffer | tuple[engine.Pages, int],
                engine.HbmBuffer | tuple[engine.Pages, int],
            ]
        ] = []
        batches: list[
            list[
                tuple[
                    engine.HbmBuffer | tuple[engine.Pages, int],
                    engine.HbmBuffer | tuple[engine.Pages, int],
                ]
            ]
        ] = []
        copied = 0
        for at, (group, named) in enumerate(zip(self.groups, blocks, strict=True)):
            pages = self.pages[at]
            if pages is None:
                continue
            leased = [mirrors[chip][at] for chip in others]
            # The call's rows read a windowed group only from its first row's window on.
            span = (max(start, group.reach(end)), end)
            units = group.units(named, leased, self.run, span)
            size = len(pages)
            for unit in units:
                if size > COPY_LIMIT:
                    if copies:
                        batches.append(copies)
                        copies, copied = [], 0
                    for layer in group.layers:
                        for offset in range(0, group.page, COPY_LIMIT):
                            length = min(COPY_LIMIT, group.page - offset)
                            source = layer.slice(unit[0] * group.page + offset, length, owner)
                            batches.append(
                                [
                                    (source, layer.slice(page * group.page + offset, length, chip))
                                    for chip, page in zip(others, unit[1:], strict=True)
                                ]
                            )
                    continue
                if copied + size > COPY_LIMIT:
                    batches.append(copies)
                    copies, copied = [], 0
                copies.extend(
                    ((pages, owner * self.run + unit[0]), (pages, chip * self.run + page))
                    for chip, page in zip(others, unit[1:], strict=True)
                )
                copied += size
        try:
            if copies:
                batches.append(copies)
            for batch in batches:
                self.device.copy(batch).wait()
        except RuntimeError as error:
            self.failed[request] = error
            raise
        self.covered[request] = end

    def wrote(self, request: str, end: int) -> None:
        """A call of `request`'s rows wrote its positions up to `end` on every chip."""
        if request in self.failed:
            raise self.failed[request]
        self.covered[request] = end

    def forget(self, request: str) -> None:
        """The request's mirrors hold none of its history: its blocks changed."""
        _ = self.covered.pop(request, None)
